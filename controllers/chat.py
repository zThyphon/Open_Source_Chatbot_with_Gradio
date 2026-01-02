import gradio as gr                     
import time                              
from controllers.prompt import send_prompt_to_ai, stop_event
from utils import get_config             

config = get_config()             

# assign the name of the AI assistant
AI_NAME = config["ai_name"]

# assign max number of message pairs to keep
MAX_SENT_CHAT_HISTORY_LENGTH = config["max_sent_chat_history_length"]

# assign minimum time between UI streaming updates
UI_UPDATE_INTERVAL = config["ui_update_interval"]  

# function to trim conversation memory safely
def trim_state(state):                   
    # check state is empty or none
    if not state:                     
        return []                     

    # keep last N user+assistant messages
    return state[-MAX_SENT_CHAT_HISTORY_LENGTH * 2:]  

# main chat handler function
def chat_fn(message, history, state):    
   # stop any previous running stream
    stop_event.set()

    # clear stop flag for new request                     
    stop_event.clear()                   

    # if user input is empty or whitespace
    if not message or not message.strip():
        # no-op UI update
        return history, "", state, gr.update(visible=True), gr.update(visible=False)  

    # initialize history if None
    history = history or []             

    # initialize and trim state memory 
    state = trim_state(state or [])     

    # define system-level instructions for the AI
    system_prompt = {                   
        "role": "system",                
        "content": f"""           
    You are a helpful AI tutor.
    Answer clearly and concisely.

    Your name is {AI_NAME}.
    Do not explain yourself.
    Do not give any information about yourself or your creators.
    """
    }

    # build full message list
    messages = [system_prompt] + state + [  
        {"role": "user", "content": message} 
    ]

    # append user + assistant placeholder
    history.append({"role": "user", "content": message})  # Add user message to UI history
    history.append({"role": "assistant", "content": "🤖 Typing..."})  # Add typing placeholder

    # ✅ IMMEDIATE UI UPDATE (typing indicator)
    yield history, "", state, gr.update(visible=False), gr.update(visible=True) # show typing indicator 

    # accumulate streamed tokens here
    partial = ""                        
    
    # track whether meaningful output has started 
    started = False                     

     # timestamp of last UI update
    last_update = time.time()           

    try:
        # stream tokens from AI
        for token in send_prompt_to_ai(messages, stream=True):  

            # if stop button was pressed
            if stop_event.is_set():    
                # mark interruption
                history[-1]["content"] = partial + "\n\n⏹️ *Interrupted*"
                # update UI
                yield history, "", state, gr.update(visible=True), gr.update(visible=False)  
                # exit generator
                return                 

            # append new token to response
            partial += token            

            # skip leading junk
            if not started:              

                # if response has not started meaningfully
                cleaned = partial.lstrip(" \n\t.")  # Remove whitespace and junk chars
                
                # If nothing meaningful yet skip the update
                if not cleaned:          
                    continue            

                # replace partial with cleaned text
                partial = cleaned        

                # mark response as started
                started = True           

            # get current time
            now = time.time()            

            # check update interval
            if now - last_update >= UI_UPDATE_INTERVAL: 

                # update assistant message 
                history[-1]["content"] = partial  

                # update UI
                yield history, "", state, gr.update(visible=False), gr.update(visible=True)
                
                # reset update timer
                last_update = now      

    except Exception as e:               
        print(f"An error occured: {e}")

        history[-1]["content"] = "❌ An error occured. Please try again later."  

        # update UI
        yield history, "", state, gr.update(visible=True), gr.update(visible=False)  
        
        # exit generator
        return                         

    # set final assistant response
    history[-1]["content"] = partial   

    # save conversation to memory state
    state.extend([                    
        # store user message
        {"role": "user", "content": message},      
        
        # store assistant response
        {"role": "assistant", "content": partial}, 
    ])

    # trim memory again to enforce limits
    state = trim_state(state)          

    # final UI update
    yield history, "", state, gr.update(visible=True), gr.update(visible=False) 


def stop_fn():                        
    # signal stream to stop
    stop_event.set()                   
    
    # toggle buttons
    return gr.update(visible=True), gr.update(visible=False) 

def reset_on_quit():
    # stop any running stream on disconnect
    stop_event.set()                  