import torch


def generate_summary(chunks, tokenizer, model, max_chunks=4):
    """
    Generates a concise summary using first few chunks.
    """

    selected_chunks = chunks[:max_chunks]
    context = "\n\n".join([doc.page_content[:800] for doc in selected_chunks])

    prompt = f"""
Summarize the following document concisely:

{context}

Summary:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False
        )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    summary = full_output[len(prompt):].strip()

    return summary


def generate_key_insights(chunks, tokenizer, model, max_chunks=4):
    """
    Extracts key insights from document.
    """

    selected_chunks = chunks[:max_chunks]
    context = "\n\n".join([doc.page_content[:800] for doc in selected_chunks])

    prompt = f"""
Extract 5 key insights from the following document:

{context}

Key Insights:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False
        )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    insights = full_output[len(prompt):].strip()

    return insights


def generate_faqs(chunks, tokenizer, model, max_chunks=4):
    """
    Generates FAQs from document.
    """

    selected_chunks = chunks[:max_chunks]
    context = "\n\n".join([doc.page_content[:800] for doc in selected_chunks])

    prompt = f"""
Generate 5 relevant FAQs with answers from the document below:

{context}

FAQs:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False
        )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    faqs = full_output[len(prompt):].strip()

    return faqs
