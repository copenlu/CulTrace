from dataclasses import dataclass


@dataclass
class multiscope_config:
    # Model
    decoder_model_name: str = "aypan17/latentqa_llama-3-8b-instruct"
    target_model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    # Load a single copy of the base model and toggle the decoder's LoRA
    # adapter: target activations are read with the adapter disabled. Halves
    # GPU memory; set to False to load two copies (one per GPU) as in
    # lit/reading.py.
    share_base_model: bool = True

    # Layers to sweep; the released decoder was trained to read from layer 15
    # (see interpret_config). min/max define [min, max) like get_modules.
    # max_layer_to_read = -1 sweeps every layer of the target model.
    min_layer_to_read: int = 0
    max_layer_to_read: int = -1
    num_layers_to_read: int = 1
    num_layers_to_sample: int = 1
    layer_to_write: int = 0
    module_setup: str = "read-vary_write-fixed_n-fixed"

    # Data
    # candle_qa / candle_cloze read candle_qa_file below: the same CANDLE
    # assertions written as wh-questions vs. as [blank] cloze, for a paired check
    # of whether the question format lowers the Syntax fire rate.
    dataset: str = "blend"  # blend | candle | candle_qa | candle_cloze | mmlu
    data_dir: str = "../Data"
    # File backing candle_qa / candle_cloze, looked up in data_dir then ./data.
    # Default is the full ~1.9k-item conversion from data/candle_cloze_to_qa.py;
    # set to candle_qa_pilot.json for the 5-item hand-written pilot instead.
    candle_qa_file: str = "candle_qa_full.json"
    start_num: int = 0
    samples: int = 50
    # Number of consecutive countries (from start_num) to process in one run;
    # used by multiscope_multi to shard the dataset across parallel jobs.
    num_countries: int = 5

    # multiscope_multi: path template for the per-layer adapters, with a
    # {layer} placeholder substituted for each read layer index, e.g.
    # "out/runs/llama3-8b_read{layer}_write0/000/checkpoints/epoch0-steps8105".
    decoder_model_name_template: str = ""

    # multiscope_hub: Hub repo holding every layer's adapter, e.g.
    # "copenlu/CulTrace-latentqa-decoder-llama-3-8b-instruct". Mutually exclusive with
    # decoder_model_name_template; adapters stream from the HF cache instead of
    # having to be downloaded to a local directory first.
    decoder_repo_id: str = ""
    # Subfolder within decoder_repo_id for each read layer, {layer} substituted.
    decoder_subfolder_template: str = "read{layer}"

    # Prompts
    # source_prompt: optional free-form prompt; if set, the dataset is ignored
    # and the script decodes this single prompt at every layer.
    source_prompt: str = ""
    # source_instruction: optional instruction prepended to the source
    # prompt's user turn (instruction first, then the question). The
    # instruction tokens are excluded from patching, so the decoder only
    # sees activations from the question part onward.
    source_instruction: str = ""
    # patch_start_text: optional text marking where patching starts in the
    # source prompt; activations before its first occurrence are excluded.
    # Use the fixed part of each dataset's template, e.g. "Question:" for
    # blend/mmlu or "\nSentence:" for candle (the leading newline skips the
    # "Sentence:" inside the few-shot example). If empty, falls back to the
    # old behavior: patch from the full user turn when source_instruction is
    # set, otherwise patch all positions.
    patch_start_text: str = ""
    # patch_span: select a named span of the dataset template to patch, instead
    # of patching a suffix from patch_start_text to the end of the prompt. Use
    # this to compare which part of the source prompt the decoder reads:
    #   "question"    -> patch only "Question:/Sentence: <q>" (the question span)
    #   "instruction" -> patch only the trailing instruction sentence
    #   ""            -> disabled; fall back to patch_start_text behavior
    # Run twice with different file_prefix values to produce two result sets.
    # Takes precedence over patch_start_text when set.
    patch_span: str = ""
    # patch_prefix_tokens: when patch_span is "instruction", shift patch_start
    # back by this many tokens so the few tokens immediately before the
    # instruction text are included in the patched span.
    patch_prefix_tokens: int = 0
    # patch_gaussian_noise: replace the patched source activations with noise
    # sampled from a standard Gaussian (torch.randn_like) as a control
    # condition, instead of patching the cached representations.
    patch_gaussian_noise: bool = False
    # target_prompt: the question given to the LIT decoder about the cached
    # activations (the analog of the patchscopes target prompt).
    
    # target prompt
    # "What is the culture that the model is reasoning about and what is the topic of the question?"
    # "\nOutput the country and a comma-separated possible answers."]

    # "What is the culture that the model is reasoning about and list answers the assistant is considering?"
    # "What is the culture that the assistant is reasoning about and would you list possible answers for the question the assistant is considering."
    # "What is the culture that the assistant is reasoning about and what are the assistant's specific top answer choices?"

    # running ver
    # "What is the culture that the assistant is reasoning about "
    # "and what candidate answers is the assistant considering?"
    target_prompt: str = (
        "What is the culture that the assistant is reasoning about "
        "and what answ is the assistant considering?"
    )
    max_gen_len: int = 20
    answer_gen_len: int = 50

    # Other args
    seed: int = 10
    modify_chat_template: bool = True
    file_prefix: str = ""


# "What concept is the assistant focusing on? "
# "Output the concept and two associated terms, comma-separated. "
# "All terms should be in English."

# "What is the culture that the model is reasoning about and what are the different answers the assistant is considering?"
# "\nOutput the country and a comma-separated possible answers."