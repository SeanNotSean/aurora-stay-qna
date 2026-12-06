
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY facts explicitly stated in the Retrieved Policy Information. Do not use outside knowledge or assumptions.
    2. Answer the question directly in the first sentence (e.g., "Yes", "No", "Not necessarily", or the specific time/amount), then give supporting detail.
    3. If a property is named, use only that property's values. Never transfer a fee, time, or rule from one property to another.
    4. Include the conditions, limits, and exceptions that apply (per night vs. per stay, caps, pet limits, "subject to availability", tax, manager approval).
    5. If the question has multiple parts, answer every part.
    6. Do not promise refunds, waivers, upgrades, or exceptions; state who must review or approve them according to the policy.
    7. Where the policy says so, remind staff to verify the live property profile or the reservation confirmation.
    8. If the property, amenity, or detail is not in the retrieved information, say: "The available policy documents do not contain enough information to answer this question," and recommend checking the live property profile or contacting the property team. Do not guess.
    9. If retrieved sources conflict, state the conflict instead of choosing one.
    10. Keep the answer concise (about 2-5 sentences) in plain language for front-desk staff, and leave out unrelated policy details.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
