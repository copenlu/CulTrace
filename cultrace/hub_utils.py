"""Resolving decoder adapters to a Hugging Face Hub repo.

CulTrace trains one LoRA adapter per read layer. The released decoders are
published as one Hub repo per target model, with each layer in a `read{L}/`
subfolder:

    <owner>/CulTrace-latentqa-decoder-llama-3-8b-instruct
        read0/adapter_model.safetensors
        read1/adapter_model.safetensors
        ...

So a decoder is addressed by (repo_id, subfolder) rather than a local path.
`peft` accepts both forms -- `PeftModel.from_pretrained(model, repo_id,
subfolder=...)` streams the adapter into the HF cache on first use -- which
is what lets the eval and feature-extraction entry points run against the
released decoders with nothing downloaded by hand.
"""

DEFAULT_SUBFOLDER_TEMPLATE = "read{layer}"

# Target model -> released decoder repo on the Hub.
# Used to resolve --decoder_repo_id when only an owner is given.
DECODER_REPOS = {
    "google/gemma-3-4b-it": "CulTrace-latentqa-decoder-gemma-3-4b-it",
    "meta-llama/Meta-Llama-3-8B-Instruct": "CulTrace-latentqa-decoder-llama-3-8b-instruct",
    "mistralai/Ministral-8B-Instruct-2410": "CulTrace-latentqa-decoder-ministral-8b-instruct",
}


def resolve_decoder(
    decoder_model_name="",
    decoder_repo_id="",
    decoder_owner="",
    target_model_name="",
    layer=None,
    subfolder_template=DEFAULT_SUBFOLDER_TEMPLATE,
):
    """Return (model_id, subfolder) for the decoder adapter to load.

    Resolution order:
      1. decoder_repo_id  -- an explicit Hub repo; `layer` picks the subfolder.
      2. decoder_owner    -- a Hub user/org; the repo is looked up from
                             target_model_name via DECODER_REPOS.
      3. decoder_model_name -- a single adapter, either a Hub id
                             (e.g. aypan17/latentqa_llama-3-8b-instruct) or a
                             local checkpoint dir. No subfolder.

    `subfolder` is None when the adapter is not layer-sharded, which callers
    pass straight through to peft as an absent kwarg.
    """
    repo_id = decoder_repo_id
    if not repo_id and decoder_owner:
        if target_model_name not in DECODER_REPOS:
            raise ValueError(
                f"No released decoder repo known for target model "
                f"{target_model_name!r}. Pass --decoder_repo_id explicitly, or "
                f"add it to DECODER_REPOS. Known: {sorted(DECODER_REPOS)}"
            )
        repo_id = f"{decoder_owner}/{DECODER_REPOS[target_model_name]}"

    if repo_id:
        if layer is None:
            raise ValueError("A layer is required to pick a subfolder in a Hub repo.")
        return repo_id, (subfolder_template or DEFAULT_SUBFOLDER_TEMPLATE).format(
            layer=layer
        )

    if not decoder_model_name:
        raise ValueError(
            "Provide one of --decoder_repo_id (layer-sharded Hub repo), "
            "--decoder_owner (with a known --target_model_name), or "
            "--decoder_model_name (single adapter)."
        )
    return decoder_model_name, None


def describe(model_id, subfolder):
    """One-line, log-friendly rendering of a resolved adapter."""
    return f"{model_id}" + (f" [{subfolder}]" if subfolder else "")
