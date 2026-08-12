"""Standalone eval of a decoder checkpoint (perplexity on the eval set).

Mirrors the eval block of lit/train.py, but loads a finished decoder instead
of evaluating mid-training. Must be launched with torchrun.

Decoders resolve from the Hub by default -- nothing has to be downloaded by
hand. Point --decoder_repo_id at a layer-sharded repo and --min_layer_to_read
picks the `read{layer}` subfolder:

    torchrun --nnodes 1 --nproc-per-node 1 -m cultrace.eval \
        --decoder_repo_id <owner>/CulTrace-latentqa-decoder-llama-3-8b-instruct \
        --min_layer_to_read 15 --max_layer_to_read 16 \
        --target_model_name meta-llama/Meta-Llama-3-8B-Instruct \
        --eval_stimulus_completion data/eval/stimulus_completion.json \
        --eval_stimulus data/eval/stimulus.json \
        --eval_control data/eval/control.json \
        --eval_qa data/eval/qa.json

--decoder_owner <hf-user> is shorthand that derives the repo from
--target_model_name. --decoder_model_name still takes a single adapter,
either a Hub id or a local checkpoint dir.
"""

import random

import fire
import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from lit.configs.train_config import train_config
from lit.utils.dataset_utils import (
    DataCollatorForLatentQA,
    get_dataset,
    get_dist_batch_sampler,
)
from lit.utils.infra_utils import (
    update_config,
    get_tokenizer,
    get_model,
    get_modules,
)
from lit.utils.activation_utils import latent_qa
from cultrace.hub_utils import resolve_decoder, describe


def main(
    decoder_model_name="",
    decoder_repo_id="",
    decoder_owner="",
    decoder_subfolder_template="read{layer}",
    **kwargs,
):
    dist.init_process_group("nccl")
    assert torch.cuda.is_available()
    args = train_config()
    update_config(args, **kwargs)
    assert args.eval_qa != "", "Provide --eval_qa (and the other eval data files)"

    # Resolve the adapter before loading anything, so a bad reference fails
    # fast instead of after the base model is on the GPU.
    decoder_id, decoder_subfolder = resolve_decoder(
        decoder_model_name=decoder_model_name,
        decoder_repo_id=decoder_repo_id,
        decoder_owner=decoder_owner,
        target_model_name=args.target_model_name,
        layer=args.min_layer_to_read,
        subfolder_template=decoder_subfolder_template,
    )

    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    torch.cuda.set_device(device)
    seed = args.seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tokenizer = get_tokenizer(args.target_model_name)
    dataset_eval = get_dataset(args, tokenizer, train=False)
    eval_dataloader = torch.utils.data.DataLoader(
        dataset_eval,
        num_workers=args.num_workers_dataloader,
        pin_memory=True,
        collate_fn=DataCollatorForLatentQA(
            tokenizer,
            mask_all_but_last=False,
            nudge_persona=args.nudge_persona,
            modify_chat_template=args.modify_chat_template,
        ),
        batch_sampler=get_dist_batch_sampler(dataset_eval, args, "val"),
    )

    target_model = get_model(
        args.target_model_name, tokenizer, device=device, rank=rank
    )
    decoder_model = get_model(
        args.target_model_name,
        tokenizer,
        load_peft_checkpoint=decoder_id,
        peft_subfolder=decoder_subfolder,
        device=device,
        rank=rank,
    )
    decoder_model.eval()
    module_read, module_write = get_modules(
        target_model, decoder_model, **args.__dict__
    )

    total_loss = torch.zeros(1, device=device)
    num_batches = torch.zeros(1, device=device)
    pbar = tqdm(
        colour="green",
        desc="Evaluating",
        total=len(eval_dataloader),
        dynamic_ncols=True,
        disable=rank != 0,
    )
    for batch in eval_dataloader:
        for key in batch.keys():
            batch[key] = batch[key].to(device)
        layer_idx = np.random.choice(len(module_read))
        outputs = latent_qa(
            batch,
            target_model,
            decoder_model,
            module_read[layer_idx],
            module_write[layer_idx],
            tokenizer,
            mask_verbs=True,
            shift_position_ids=args.shift_position_ids,
            no_grad=True,
        )
        total_loss += outputs.loss.detach().float()
        num_batches += 1
        pbar.update(1)
    pbar.close()

    dist.all_reduce(total_loss)
    dist.all_reduce(num_batches)
    avg_loss = (total_loss / num_batches).item()
    if rank == 0:
        print(f"Decoder: {describe(decoder_id, decoder_subfolder)}")
        print(f"Read layers: [{args.min_layer_to_read}, {args.max_layer_to_read}), write layer: {args.layer_to_write}")
        print(f"Eval batches: {int(num_batches.item())}")
        print(f"Eval loss: {avg_loss:.4f}")
        print(f"Eval perplexity: {np.exp(avg_loss):.4f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    fire.Fire(main)
