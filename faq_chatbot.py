import tkinter as tk
from tkinter import scrolledtext
import json
import nltk
import string
from datetime import datetime

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- Download NLTK Data ---------------- #

nltk.download("punkt")
nltk.download("stopwords")

# ---------------- Load FAQ Data ---------------- #

with open("faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)

questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

stop_words = set(stopwords.words("english"))

# ---------------- Text Preprocessing ---------------- #

def preprocess(text):
    text = text.lower()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
        and word not in string.punctuation
    ]

    return " ".join(tokens)


processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(processed_questions)

# ---------------- GUI ---------------- #

root = tk.Tk()
root.title("🤖 AI FAQ Chatbot")
root.geometry("900x700")
root.configure(bg="#dbeafe")

# ---------------- Title ---------------- #

title = tk.Label(
    root,
    text="🤖 AI FAQ Chatbot",
    font=("Segoe UI", 22, "bold"),
    bg="#2563eb",
    fg="white",
    pady=10
)

title.pack(fill="x")

# ---------------- Chat Area ---------------- #

chat_area = scrolledtext.ScrolledText(
    root,
    wrap=tk.WORD,
    font=("Segoe UI", 11),
    bg="white",
    fg="black",
    padx=10,
    pady=10
)

chat_area.pack(
    padx=15,
    pady=15,
    fill=tk.BOTH,
    expand=True
)

chat_area.config(state=tk.DISABLED)

# ---------------- Bottom Frame ---------------- #

bottom_frame = tk.Frame(root, bg="#dbeafe")
bottom_frame.pack(fill="x", padx=10, pady=10)

# ---------------- Input Box ---------------- #

entry = tk.Entry(
    bottom_frame,
    font=("Segoe UI", 13),
    relief="solid",
    bd=2
)

entry.pack(
    side=tk.LEFT,
    fill=tk.X,
    expand=True,
    padx=(0, 10),
    ipady=8
)

# ---------------- Time ---------------- #

def timestamp():
    return datetime.now().strftime("%I:%M %p")

# ---------------- Add Message ---------------- #

def add_message(sender, message):

    chat_area.config(state=tk.NORMAL)

    chat_area.insert(
        tk.END,
        f"[{timestamp()}]\n{sender}: {message}\n\n"
    )

    chat_area.config(state=tk.DISABLED)

    # Auto-scroll
    chat_area.see(tk.END)

# ---------------- Welcome Message ---------------- #

add_message(
    "🤖 Bot",
    "👋 Welcome to the AI FAQ Chatbot!\n\n"
    "I can answer questions about:\n\n"
    "• Artificial Intelligence\n"
    "• Machine Learning\n"
    "• Deep Learning\n"
    "• Python\n"
    "• Databases & DBMS\n"
    "• SQL\n"
    "• HTML, CSS & JavaScript\n"
    "• Java, C & C++\n"
    "• Git & GitHub\n"
    "• Data Science\n"
    "• NumPy, Pandas & Matplotlib\n"
    "• Cloud Computing\n"
    "• Cyber Security\n"
    "• Algorithms\n"
    "• APIs\n\n"
    "💡 Type your question below and press Enter."
)
# ---------------- Send Message ---------------- #

def send_message(event=None):

    user_input = entry.get().strip()

    if user_input == "":
        return

    # Show user message
    add_message("👩 You", user_input)

    # Clear input box
    entry.delete(0, tk.END)

    # Preprocess user input
    processed = preprocess(user_input)

    # Convert to TF-IDF vector
    user_vector = vectorizer.transform([processed])

    # Calculate similarity
    similarity = cosine_similarity(user_vector, X)

    best_index = similarity.argmax()
    best_score = similarity[0][best_index]

    # Return best answer if similarity is good
    if best_score >= 0.30:
        response = answers[best_index]
    else:
        response = (
            "❌ Sorry! I couldn't find a matching answer.\n"
            "Please ask another AI or programming-related question."
        )

    # Display bot response
    add_message("🤖 Bot", response)


# ---------------- Send Button ---------------- #

send_button = tk.Button(
    bottom_frame,
    text="📤 Send",
    command=send_message,
    font=("Segoe UI", 11, "bold"),
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    activeforeground="white",
    relief="flat",
    padx=20,
    pady=8,
    cursor="hand2"
)

send_button.pack(side=tk.RIGHT)

# ---------------- Keyboard Shortcut ---------------- #

entry.bind("<Return>", send_message)

# Focus cursor in input box
entry.focus()

# ---------------- Footer ---------------- #

footer = tk.Label(
    root,
    text="Developed using Python • NLTK • Scikit-learn • TF-IDF • Cosine Similarity",
    font=("Segoe UI", 9),
    bg="#dbeafe",
    fg="#374151"
)

footer.pack(pady=(0, 8))

# ---------------- Run Application ---------------- #

root.mainloop()