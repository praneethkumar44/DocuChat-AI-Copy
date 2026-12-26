
import time

from rag import (
    extract_text,
    create_chunks,
    load_embedding_model,
    create_index,
    search_documents,
    load_llm,
    generate_answer
)

# Load models
print("Loading AI models...")

model = load_embedding_model()
tokenizer, llm = load_llm()

# Process PDF
with open("sample_employee_handbook.pdf", "rb") as pdf:

    pages = extract_text(pdf)

chunks = create_chunks(pages)
index = create_index(chunks, model)

# Evaluation dataset
test_cases = [
    {
        "question": "What are the office working hours?",
        "expected": "9 AM to 6 PM",
        "page": 1
    },
    {
        "question": "Can employees work from home?",
        "expected": "Two days per week with manager approval",
        "page": 1
    },
    {
        "question": "What are the weekly holidays?",
        "expected": "Saturday and Sunday",
        "page": 1
    },
    {
        "question": "What is the capital of India?",
        "expected": "Information not found",
        "page": None
    },
    {
        "question": "What is the distance between Earth and Mars?",
        "expected": "Information not found",
        "page": None
    }
]

correct_answers = 0
retrieval_hits = 0
answerable_questions = 0
correct_rejections = 0
unanswerable_questions = 0
total_time = 0

# Run evaluation
for test in test_cases:

    question = test["question"]

    start_time = time.perf_counter()

    results = search_documents(
        question,
        chunks,
        index,
        model,
        k=3,
        threshold=0.35
    )

    answer = generate_answer(
        question,
        results,
        tokenizer,
        llm
    )

    elapsed = time.perf_counter() - start_time

    total_time += elapsed

    print("\n" + "=" * 50)
    print("Question:", question)
    print("Expected:", test["expected"])
    print("AI Answer:", answer)
    print("Response time:", round(elapsed, 2), "seconds")

    retrieved_pages = [
        result["page"] for result in results
    ]

    print("Retrieved pages:", retrieved_pages)

    # Manual answer evaluation
    rating = input("Is the answer correct? (y/n): ")

    while rating.lower().strip() not in ["y", "n"]:
        rating = input("Enter y or n: ")

    is_correct = rating.lower().strip() == "y"

    if is_correct:
        correct_answers += 1

    # Page-level retrieval evaluation
    if test["page"] is not None:

        answerable_questions += 1

        if test["page"] in retrieved_pages:
            retrieval_hits += 1

    else:

        unanswerable_questions += 1

        if is_correct:
            correct_rejections += 1


# Calculate metrics
accuracy = correct_answers / len(test_cases) * 100

retrieval_accuracy = (
    retrieval_hits / answerable_questions * 100
)

rejection_accuracy = (
    correct_rejections / unanswerable_questions * 100
)

average_time = total_time / len(test_cases)

# Display final results
print("\n" + "=" * 50)
print("DOCUCHAT AI - EVALUATION REPORT")
print("=" * 50)

print("Total questions:", len(test_cases))
print("Correct answers:", correct_answers)
print(f"Answer accuracy: {accuracy:.2f}%")
print(f"Page Hit@3: {retrieval_accuracy:.2f}%")
print(f"Rejection accuracy: {rejection_accuracy:.2f}%")
print(f"Average response time: {average_time:.2f} seconds")
