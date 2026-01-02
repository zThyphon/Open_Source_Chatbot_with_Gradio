import threading                             
from llama_cpp import Llama                  
from pathlib import Path                    
from utils import get_config           

config = get_config()

# get model path
MODEL_PATH = Path(config["llm_path"]) 

# maximum tokens the model can generate per response
MAX_GENERATED_TOKENS = config["max_generated_tokens"]  

# maximum total tokens allowed in the context window
MAX_CONTEXT_TOKENS = config["max_context_tokens"]      

# number of CPU threads used for inference
N_THREADS = config["number_of_threads"]     

# batch size for token processing
N_BATCH = config["number_of_batch"]         

# event used to interrupt generation safely
stop_event = threading.Event()               

# lock to prevent concurrent model inference
generation_lock = threading.Lock()           

# check if the model file exists
if not MODEL_PATH.exists():                  
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

llm = Llama(                                 # initialize the Llama model
    model_path=str(MODEL_PATH),              # path to the model file as a string
    n_ctx=MAX_CONTEXT_TOKENS,                # set the context window size
    n_threads=N_THREADS,                     # set number of CPU threads
    n_batch=N_BATCH,                         # set token batch size
    use_mmap=True,                           # use memory mapping for faster loading
    verbose=False,                           # disable verbose logging
)

def build_prompt(messages):                
    # initialize list to store prompt sections
    prompt_parts = []                       

    # iterate over all chat messages
    for m in messages:                       

        # extract message role (system/user/assistant)
        role = m["role"]                     

        # extract and clean message content
        content = m["content"].strip()       

        if role == "system":                 
            # append directly without role prefix
            prompt_parts.append(content)     

        elif role == "user":                
            # prefix with "User"
            prompt_parts.append(f"User:\n{content}")  

        elif role == "assistant":       
            prompt_parts.append(f"Assistant:\n{content}")  

    # signal the model to start generating a response
    prompt_parts.append("Assistant:")       

    # join sections into final prompt string 
    return "\n\n".join(prompt_parts) + "\n" 

 # venerator function to stream tokens from the model
def send_prompt_to_ai(messages, stream=True):
    # build the full prompt from messages
    prompt = build_prompt(messages)           

    # ensure only one generation runs at a time
    with generation_lock:                     
        for chunk in llm(                     # call the model with streaming enabled
            prompt,                           # input prompt text
            max_tokens=MAX_GENERATED_TOKENS,  # maximum number of tokens to generate
            temperature=0.4,                  # sampling temperature (lower = more deterministic)
            top_p=0.9,                        # nucleus sampling cutoff
            repeat_penalty=1.05,              # penalty to reduce repetition

            # ✅ ONLY true EOS token
            stop=["</s>"],                    # stop generation when EOS token is encountered

            stream=True,                      # enable streaming output
        ):
            # user interrupted or new prompt arrived
            if stop_event.is_set():            # check if generation should stop
                break                          # exit generation loop immediately

            token = chunk["choices"][0]["text"]  # extract generated token text
            if token:                          # ensure token is not empty
                yield token                   # yield token to the caller incrementally