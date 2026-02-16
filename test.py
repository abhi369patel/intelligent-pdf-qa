from src.chunking import load_pdf, split_into_chunks
from src.embeddings import get_embedding_model
from src.vectorstore import create_vector_store
from src.llm import get_llm
from src.rag_pipeline import build_rag_chain
from src.advanced_features import (
    generate_summary,
    generate_key_insights,
    generate_faqs
)


PDF_PATH = "data/sample.pdf"


def main():

    print("=" * 60)
    print("📄 INTELLIGENT PDF QA SYSTEM")
    print("=" * 60)

    print("\nLoading document...")
    documents = load_pdf(PDF_PATH)
    chunks = split_into_chunks(documents)

    print("Loading embeddings...")
    embeddings = get_embedding_model()

    print("Creating vector store...")
    vectorstore = create_vector_store(chunks, embeddings)

    print("Loading local LLM...")
    tokenizer, model = get_llm()

    print("Building RAG pipeline...")
    rag = build_rag_chain(vectorstore, tokenizer, model)

    print("\n✅ System Ready.")
    print("=" * 60)

    while True:

        print("\nChoose an option:")
        print("1 - Ask Question")
        print("2 - Generate Summary")
        print("3 - Generate Key Insights")
        print("4 - Generate FAQs")
        print("5 - Exit")

        choice = input("\nEnter choice (1-5): ")

        if choice == "1":
            question = input("\nEnter your question:\n> ")
            print("\nGenerating answer...\n")
            response = rag(question)

            print("\n📌 ANSWER\n")
            print(response["result"])

        elif choice == "2":
            print("\nGenerating summary...\n")
            summary = generate_summary(chunks, tokenizer, model)
            print("\n📑 SUMMARY\n")
            print(summary)

        elif choice == "3":
            print("\nGenerating key insights...\n")
            insights = generate_key_insights(chunks, tokenizer, model)
            print("\n💡 KEY INSIGHTS\n")
            print(insights)

        elif choice == "4":
            print("\nGenerating FAQs...\n")
            faqs = generate_faqs(chunks, tokenizer, model)
            print("\n❓ FAQs\n")
            print(faqs)

        elif choice == "5":
            print("\nExiting system. Goodbye!")
            break

        else:
            print("\nInvalid choice. Please select 1–5.")


if __name__ == "__main__":
    main()
