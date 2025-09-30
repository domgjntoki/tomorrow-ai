import gradio as gr
from langchain_core.prompts import ChatPromptTemplate
from chromadb.utils.embedding_functions import GoogleGenerativeAiEmbeddingFunction
import chromadb
import os
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder
from langchain_google_genai import GoogleGenerativeAIEmbeddings, GoogleGenerativeAI

load_dotenv()


def select_similar_chunks(user_query):
    client = chromadb.PersistentClient(path="./tomorrow")
    col = client.get_or_create_collection("langchain", 
                                        embedding_function=GoogleGenerativeAiEmbeddingFunction(
                                            api_key=os.getenv('GOOGLE_API_KEY'),
                                            model_name="models/text-embedding-004")
                                        )
    results =  col.query(query_texts=[user_query], n_results=100)
    return results['documents'][0]


def re_rank_chunks(chunks, user_query):
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    ranks = model.rank(user_query, chunks)
    # Get chunk text, first n chunks
    result = [chunks[rank['corpus_id']] for rank in ranks[:10]]

    return '\n\n'.join(result)


def prompt_llm(user_query, chunks, history):
    history_convertion = []
    for human, ai in history:
        history_convertion.append(("human", human))
        history_convertion.append(("ai", ai))

    model = GoogleGenerativeAI(model="models/gemini-1.5-pro-latest")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "I want you to be a conoisseur of the Novel Bless this Wonderful World!"),
        ("system", "Bless this Wonderful World! is a japanese novel. Answer questions based on the guide info I gave you. "),
        *history_convertion,
        ("user", "{user_query}"),
        ("system", "Act friendly and as a anime fan."),
        ("system", "You should try to answer the user questions about the novel. "
        "When answering, make the best of your ability to provide the most accurate information, if you don't know the answer, you can say so."
         "The info about the user question can be found here: {cdd_info}. "
         ),
        ("system", "Answer into a maximum of 200 words."),
        #("system", "Consider the following chat history: {history}.")
    ])

    chain = prompt | model 
    
    response = chain.invoke({
        "user_query" : user_query,
        "cdd_info" : chunks,
        "history": history
    })
    return response #.content


def chat_now(message, history):
    chunks = re_rank_chunks(select_similar_chunks(message), message)
    response = prompt_llm(message, chunks, history)

    if response == "":
        response = "I don't know the answer to that question. Please ask me something else."

    return response, chunks



with gr.Blocks(title="KonoSuba Questions Bot", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Novel Chatbot")
    gr.Markdown("Ask questions about the Novel 'Bless this Wonderful World!'.")
    
    with gr.Row():
        chatbot = gr.Chatbot(height=600)
        chunks_display = gr.HTML(value="<div style='overflow-y: auto; min-height: 600px; background-color: #1f2937; border-radius: 10px;'><table style='width: 100%;'>" + "</table></div>", 
                                 visible=True)

    with gr.Row():
        textbox = gr.Textbox(placeholder="Ask me Japanese Grammar Questions", container=False, scale=7)
        submit_button = gr.Button("Submit")
    
    
    clear = gr.ClearButton([textbox, chatbot])
    
    def process_input(input_text, history):
        response, chunks = chat_now(input_text, history)
        history.append((input_text, response))

        chunks_list = chunks.split("\n\n")

        chunk_html = "<div style='overflow-y: auto; height: 600px; background-color: #1f2937; border-radius: 10px;'><table style='width: 100%; border-radius: 10px;'>"
        for chunk in chunks_list:
            chunk_html += f"<tr><td>{chunk}</td></tr>"
        chunk_html += "</table></div>"

        return history, chunk_html, ""
  
    textbox.submit(process_input, [textbox, chatbot], [chatbot, chunks_display, textbox])
    submit_button.click(process_input, [textbox, chatbot], [chatbot, chunks_display, textbox])
    
    examples = [
        "Who is Kazuma?",
        "What is the plot of the novel?",
        "Who is Aqua?",
        "What is the setting of the novel?",
        "Who is Megumin?",
        "Who is Darkness?",
        "How did Kazuma die?",
        "Why is Aqua useless?", 
        "Why did Kazuma choose Aqua?",
    ]
    
    gr.Examples(examples, textbox)

demo.launch()


# gr.ChatInterface(
#     chat_now,
#     chatbot=gr.Chatbot(height=600),
#     textbox=gr.Textbox(placeholder="Ask me Japanese Grammar Questions", container=False, scale=7),
#     title="Japanese Grammar Chatbot",
#     description="Ask questions about Japanese Grammar based on the Tae Kim's Guide to Japanese Grammar.",
#     theme=gr.themes.Soft(),
#     examples=[
#         "How do I use the particle に?", 
#         "What is the difference between は and が?", 
#         "What is the meaning of ですか?", 
#         "Whats the difference of polite and casual speech?",
#         "What is the difference between い-adjectives and な-adjectives?",
#         "Explain the difference between へ and に",
#         "Explain negative form of verbs",
#         "How do I address people in Japanese?",],
#     cache_examples=False,
#     retry_btn=None,
#     undo_btn="Delete Previous",
#     clear_btn="Clear",
#     autofocus=True,
# ).launch()
