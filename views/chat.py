import gradio as gr                    
from utils import get_config           

config = get_config()                   

# get app name from config
APP_NAME = config["app_name"]            

# factory function to build the Gradio app
def build_gradio_app(chat_fn, stop_fn, reset_on_quit):  

    # create a Gradio Blocks container
    with gr.Blocks(                      
        title=f"{APP_NAME}",             # set browser tab title
    ) as app:                            # assign Blocks instance to `app`

        # display app title header in the UI
        gr.Markdown(f"# 🤖 {APP_NAME}")  

        # create persistent session state for chat memory
        chat_state = gr.State([])       

        # create chatbot UI component with DOM id
        chatbot = gr.Chatbot(elem_id="chatbot")  

        with gr.Row():
            # create text input box for user messages
            msg = gr.Textbox(            
                placeholder="Type your message...",  # placeholder text in input box
                show_label=False,        # hide textbox label
                scale=4,                 # make textbox wider relative to buttons
                container=False          # disable extra container styling
            )
            send = gr.Button("Send", visible=True)  # create Send button (visible initially)
            stop = gr.Button("Stop", visible=False) # create Stop button (hidden initially)

        send.click(                      # bind click event to Send button
            chat_fn,                     # function to handle chat submission
            inputs=[msg, chatbot, chat_state],  # inputs passed to chat function
            outputs=[chatbot, msg, chat_state, send, stop],  # outputs returned by chat function
            show_progress=False          # disable loading spinner
        )

        # bind enter key submission for textbox
        msg.submit(                      
            chat_fn,                     # same chat handler function
            inputs=[msg, chatbot, chat_state],  # inputs passed to chat function
            outputs=[chatbot, msg, chat_state, send, stop],  # outputs updated on submit
            show_progress=False          # disable loading spinner
        )

        # bind click event to Stop button
        stop.click(                      
            stop_fn,                     # function to stop streaming generation
            outputs=[send, stop],        # toggle Send and Stop buttons
            show_progress=False          # disable loading spinner
        )

        # correct unload usage
        app.unload(reset_on_quit)        

    # enable request queuing for concurrency handling
    app.queue()                          
    return app