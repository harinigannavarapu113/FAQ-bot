import streamlit as st
from chatbot_core import load_faqs, get_best_answer, learn_new

st.set_page_config(page_title="FAQ Chatbot", page_icon="💬")
st.title("💬 AI-Powered FAQ Chatbot")
st.markdown("Ask your question below. If I don't know the answer, you can teach me!")

faq_data = load_faqs()
user_input = st.text_input("🧠 Your Question:")

if user_input:
    answer = get_best_answer(user_input, faq_data)
    if answer:
        st.success("🤖 " + answer)
    else:
        st.warning("Hmm... I don't know that yet. Can you teach me?")
        with st.form("teach_form"):
            new_answer = st.text_input("✍️ Your Answer:")
            submitted = st.form_submit_button("Teach Me")
            if submitted and new_answer:
                learn_new(user_input, new_answer)
                st.success("Thanks! I’ve learned something new.")

st.markdown("---")
if st.button("📂 View Current FAQs"):
    for item in faq_data:
        st.markdown(f"**Q:** {item['question']}  \n**A:** {item['answer']}")
