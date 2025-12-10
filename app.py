import streamlit as st
import PyPDF2
from io import BytesIO
import sqlite3
import time
import json
from collections import Counter
import re
import math
from fpdf import FPDF
from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

# ---------------------------
# Configuration
# ---------------------------
DB_PATH = "summaries.db"
st.set_page_config(
    page_title="PDF Summarizer Pro",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# Database Functions
# ---------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """CREATE TABLE IF NOT EXISTS summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            timestamp TEXT,
            pages INTEGER,
            words INTEGER,
            characters INTEGER,
            summary_text TEXT,
            original_text TEXT,
            chat_history TEXT
        )"""
    )
    conn.commit()
    conn.close()

def save_summary_to_db(title, pages, words, characters, summary_text, original_text, chat_history):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        "INSERT INTO summaries (title, timestamp, pages, words, characters, summary_text, original_text, chat_history) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (title, ts, pages, words, characters, summary_text, original_text, json.dumps(chat_history)),
    )
    conn.commit()
    rowid = c.lastrowid
    conn.close()
    return rowid

def get_all_summaries():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, title, timestamp, pages, words, characters FROM summaries ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def get_summary_by_id(sid):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM summaries WHERE id = ?", (sid,))
    row = c.fetchone()
    conn.close()
    return row

def delete_summary_by_id(sid):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM summaries WHERE id = ?", (sid,))
    conn.commit()
    conn.close()

def update_chat_history(sid, chat_history):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE summaries SET chat_history = ? WHERE id = ?", (json.dumps(chat_history), sid))
    conn.commit()
    conn.close()

# ---------------------------
# PDF Extraction (returns page-wise text)
# ---------------------------
def extract_text_from_pdf(file_bytes):
    try:
        reader = PyPDF2.PdfReader(BytesIO(file_bytes))
        text = ""
        page_count = len(reader.pages)
        page_texts = []
        
        for page in reader.pages:
            page_text = page.extract_text() or ""
            # Normalize whitespace per page
            cleaned_page_text = re.sub(r'\s+', ' ', page_text, flags=re.UNICODE).strip()
            page_texts.append(cleaned_page_text)
            if cleaned_page_text:
                text += cleaned_page_text + "\n\n"
        
        # Clean up full text
        text = re.sub(r'\s+', ' ', text, flags=re.UNICODE).strip()
        
        if len(text) < 50:
            return None, page_count, page_texts, "Text extraction failed. This might be a scanned or image-based PDF."
        
        return text, page_count, page_texts, None
    except Exception as e:
        return None, 0, [], f"Error processing PDF: {str(e)}"

# ---------------------------
# TF-IDF Summarization Algorithm (IMPROVED - SCALES WITH PAGE COUNT)
# ---------------------------
def tokenize(text):
    """Tokenize and clean text"""
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
        'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those',
        'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who',
        'when', 'where', 'why', 'how', 'all', 'each', 'every', 'both', 'few',
        'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only',
        'own', 'same', 'so', 'than', 'too', 'very', 'just', 'also'
    }
    # Gujarati + Hindi stopwords
    stop_words_indic = {
        'છે','અને','કે','પર','થી','માટે','હતું','હતા','તો','પણ','શું',
        'है','और','कि','पर','से','के','लिए','था','थे','भी','क्या'
    }

    # Merge all stopwords
    stop_words = stop_words.union(stop_words_indic)
    words = re.findall(r'\w+', text, flags=re.UNICODE)
    words = [w for w in words if len(w) > 2 and w.lower() not in stop_words]
    return words

def split_into_sentences(text):
    """Split text into sentences (supports Indic danda)"""
    sentences = re.split(r'[.!?।]+', text)
    return [s.strip() for s in sentences if len(s.strip()) > 10]

def calculate_tf(words):
    """Calculate term frequency"""
    word_count = Counter(words)
    total_words = len(words) if len(words) > 0 else 1
    return {word: count / total_words for word, count in word_count.items()}

def score_sentences(sentences, text):
    """Score sentences based on word frequency"""
    words = tokenize(text)
    tf = calculate_tf(words)
    
    scored = []
    for idx, sentence in enumerate(sentences):
        sentence_words = tokenize(sentence)
        if not sentence_words:
            continue
            
        # Calculate score
        score = sum(tf.get(word, 0) for word in sentence_words)
        score = score / len(sentence_words)
        
        # Boost early sentences
        if idx < 3:
            score *= 1.3
        
        scored.append({
            'sentence': sentence,
            'score': score,
            'position': idx
        })
    
    return scored

def generate_summary(text, summary_type='concise', max_words=5000, page_count=1):
    """
    Generate extractive summary using TF-IDF algorithm
    NOW SCALES WITH PAGE COUNT - longer documents get longer summaries!
    """
    if not text or len(text) < 100:
        return "Text too short to summarize."
    
    # Truncate if needed
    words_list = text.split()
    if len(words_list) > max_words:
        text = ' '.join(words_list[:max_words])
    
    sentences = split_into_sentences(text)
    if len(sentences) == 0:
        return "No valid sentences found."
    
    scored_sentences = score_sentences(sentences, text)
    
    # Sort by score
    scored_sentences.sort(key=lambda x: x['score'], reverse=True)
    
    # ========================================
    # KEY IMPROVEMENT: Scale with page count
    # ========================================
    if summary_type == 'concise':
        base_percentage = 0.15
        # More pages = more minimum sentences
        min_sentences = 3 + int(page_count * 0.5)
        max_sentences = 8 + int(page_count * 0.8)
    elif summary_type == 'detailed':
        base_percentage = 0.30
        min_sentences = 8 + int(page_count * 1.2)
        max_sentences = 20 + int(page_count * 2.0)
    else:  # bullet
        base_percentage = 0.20
        min_sentences = 5 + int(page_count * 0.8)
        max_sentences = 15 + int(page_count * 1.5)
    
    # Calculate count based on percentage, then clamp to min/max
    count = int(len(sentences) * base_percentage)
    count = max(min_sentences, min(max_sentences, count))
    # ========================================
    
    # Take top sentences
    top_sentences = scored_sentences[:count]
    
    # Sort by original position
    top_sentences.sort(key=lambda x: x['position'])
    
    if summary_type == 'bullet':
        return '\n\n'.join(f"• {s['sentence']}" for s in top_sentences)
    
    return ' '.join(s['sentence'] for s in top_sentences)

def find_relevant_sentences(text, query, limit=5):
    """Find sentences relevant to query"""
    sentences = split_into_sentences(text)
    query_words = set(tokenize(query))
    
    if not query_words:
        return []
    
    scored = []
    for idx, sentence in enumerate(sentences):
        sentence_words = set(tokenize(sentence))
        match_count = len(query_words & sentence_words)
        
        if match_count > 0:
            scored.append({
                'sentence': sentence,
                'score': match_count,
                'position': idx
            })
    
    scored.sort(key=lambda x: x['score'], reverse=True)
    top = scored[:limit]
    top.sort(key=lambda x: x['position'])
    
    return [s['sentence'] for s in top]

# ---------------------------
# PAGE-WISE SUMMARY
# ---------------------------
def generate_pagewise_summary(page_texts, summary_type="concise"):
    """Generate a summary for each page and return list of dicts"""
    page_summaries = []
    for i, ptext in enumerate(page_texts, start=1):
        if not ptext or len(ptext.strip()) < 30:
            page_summary = "Not enough readable text to summarize this page."
        else:
            page_summary = generate_summary(
                ptext,
                summary_type=summary_type,
                max_words=1500,
                page_count=1
            )
        page_summaries.append({
            "page": i,
            "text": ptext,
            "summary": page_summary
        })
    return page_summaries

# ---------------------------
# Export Functions (PDF/DOCX/TXT) - reuse your existing ones
# ---------------------------
def generate_pdf_download(text, filename="summary.pdf"):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from xml.sax.saxutils import escape
    from io import BytesIO

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()

    # Normal paragraph style for wrapping
    style = styles["Normal"]
    style.fontSize = 11
    style.leading = 15

    story = []

    # Escape special chars
    safe_text = escape(text)

    # Split paragraph-wise
    paragraphs = safe_text.split("\n")

    for para in paragraphs:
        if para.strip():
            story.append(Paragraph(para, style))
            story.append(Spacer(1, 12))

    doc.build(story)
    buffer.seek(0)

    return buffer.getvalue()

def generate_docx_download(text, title):
    from docx import Document
    from io import BytesIO
    import re

    # Remove invalid XML characters
    def clean_text(s):
        # Remove NULL bytes and control characters
        return re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]', '', s)

    doc = Document()
    doc.add_heading(title, 0)
    doc.add_paragraph(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph()

    paragraphs = text.split('\n')
    for para in paragraphs:
        safe_para = clean_text(para)
        if safe_para.strip():
            doc.add_paragraph(safe_para)

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()

def generate_txt_download(summary_text, title):
    """Generate TXT"""
    content = f"{title}\n{'='*len(title)}\n{time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{summary_text}"
    return BytesIO(content.encode('utf-8'))

# ---------------------------
# Custom CSS
# ---------------------------
def load_css():
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(135deg, #1e88e5, #26c6da);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .summary-box {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1e88e5;
        margin: 1rem 0;
        white-space: pre-wrap;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .user-message {
        background: #e3f2fd;
        margin-left: 2rem;
    }
    .assistant-message {
        background: #f5f5f5;
        margin-right: 2rem;
    }
    .stat-box {
        background: linear-gradient(135deg, #1e88e5, #26c6da);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        background-color: #f0f2f6;
        border-radius: 8px 8px 0 0;
    }
    </style>
    """, unsafe_allow_html=True)

# ---------------------------
# Initialize
# ---------------------------
init_db()
load_css()

# Session state
if 'current_summary_id' not in st.session_state:
    st.session_state.current_summary_id = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'current_text' not in st.session_state:
    st.session_state.current_text = ""
if 'current_summary' not in st.session_state:
    st.session_state.current_summary = ""
if 'current_page_count' not in st.session_state:
    st.session_state.current_page_count = 1
if 'page_texts' not in st.session_state:
    st.session_state.page_texts = []
if 'uploaded_file_bytes' not in st.session_state:
    st.session_state.uploaded_file_bytes = None
if 'pagewise_summaries' not in st.session_state:
    st.session_state.pagewise_summaries = []

# ---------------------------
# Header
# ---------------------------
st.markdown('<div class="main-header">📚 PDF Summarizer Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Algorithmic PDF summarization using TF-IDF • No AI required • Summary scales with document size</div>', unsafe_allow_html=True)

# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    
    st.markdown("---")
    st.markdown("### About")
    st.info("This tool uses TF-IDF algorithm for extractive summarization. **Longer documents automatically get longer summaries!**")
    
    
   # st.markdown("---")
    #if st.button("🗑️ Clear All History", use_container_width=True):
     #   if st.checkbox("I understand this will delete all saved summaries"):
      #      conn = sqlite3.connect(DB_PATH)
       #     c = conn.cursor()
        #    c.execute("DELETE FROM summaries")
         #   conn.commit()
          #  conn.close()
           # st.success("All history cleared!")
            #st.rerun()

# ---------------------------
# Main Tabs
# ---------------------------
tab1 = st.tabs(["📝 Summarize"])[0]


# ---------------------------
# TAB 1: Summarize
# ---------------------------
with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload PDF")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Works best with text-based PDFs. Summary length scales with page count!"
        )
        
        if uploaded_file:
            file_bytes = uploaded_file.read()
            # Save uploaded bytes so we can re-generate per-page summaries later
            st.session_state.uploaded_file_bytes = file_bytes
            
            with st.spinner("Extracting text from PDF..."):
                text, page_count, page_texts, error = extract_text_from_pdf(file_bytes)
            
            if error:
                st.error(error)
            elif text:
                word_count = len(text.split())
                char_count = len(text)
                
                st.success(f"✅ Extracted {word_count:,} words from {page_count} pages")
                
                # Store in session
                st.session_state.current_text = text
                st.session_state.current_filename = uploaded_file.name
                st.session_state.current_page_count = page_count
                st.session_state.page_texts = page_texts
                
                # Reset any previous pagewise summaries
                st.session_state.pagewise_summaries = []
                
                # Show stats
                cols = st.columns(3)
                with cols[0]:
                    st.markdown(f'<div class="stat-box"><h3>{page_count}</h3><p>Pages</p></div>', unsafe_allow_html=True)
                with cols[1]:
                    st.markdown(f'<div class="stat-box"><h3>{word_count:,}</h3><p>Words</p></div>', unsafe_allow_html=True)
                with cols[2]:
                    st.markdown(f'<div class="stat-box"><h3>{char_count:,}</h3><p>Characters</p></div>', unsafe_allow_html=True)
    
    with col2:
        st.subheader("⚙️ Summary Options")
        
        summary_type = st.selectbox(
            "Summary Type",
            ["concise", "detailed", "bullet"],
            format_func=lambda x: {
                "concise": "Concise (scales with pages)",
                "detailed": "Detailed (scales with pages)",
                "bullet": "Bullet Points (scales with pages)"
            }[x]
        )
        
        max_words = st.slider(
            "Max words to process",
            min_value=1000,
            max_value=10000,
            value=5000,
            step=500,
            help="Adjust for very long documents"
        )
        
        if st.button("🚀 Generate Summary", use_container_width=True, type="primary"):
            if not st.session_state.current_text:
                st.warning("Please upload a PDF first!")
            else:
                with st.spinner("Generating summary..."):
                    # Pass page_count to generate_summary
                    summary = generate_summary(
                        st.session_state.current_text,
                        summary_type,
                        max_words,
                        st.session_state.current_page_count  # KEY: Pass page count
                    )
                    st.session_state.current_summary = summary
                    
                    # Save to database
                    summary_id = save_summary_to_db(
                        st.session_state.current_filename,
                        st.session_state.current_page_count,
                        len(st.session_state.current_text.split()),
                        len(st.session_state.current_text),
                        summary,
                        st.session_state.current_text,
                        []
                    )
                    st.session_state.current_summary_id = summary_id
                    st.session_state.chat_history = []
                
                st.success(f"Summary generated! (ID: {summary_id}) - Length scaled for {st.session_state.current_page_count} pages")
        
        # ---------------------------
        # Page-wise Summary Button
        # ---------------------------
        if st.button("📄 Generate Page-wise Summary", use_container_width=True):
            if not st.session_state.uploaded_file_bytes:
                st.warning("Please upload a PDF first!")
            else:
                with st.spinner("Generating page-wise summaries..."):
                    # Use stored page_texts
                    page_texts = st.session_state.page_texts or []
                    pagewise = generate_pagewise_summary(page_texts, summary_type=summary_type)
                    st.session_state.pagewise_summaries = pagewise
                st.success("Page-wise summaries generated!")
    
    # Display Summary
    if st.session_state.current_summary:
        st.markdown("---")
        st.subheader("📄 Summary")
        
        st.markdown(f'<div class="summary-box">{st.session_state.current_summary}</div>', unsafe_allow_html=True)
        
        # Download buttons for main summary
        st.subheader("💾 Download")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            txt_data = generate_txt_download(
                st.session_state.current_summary,
                st.session_state.current_filename
            )
            st.download_button(
                "📄 Download TXT",
                txt_data,
                file_name=f"{st.session_state.current_filename}_summary.txt",
                mime="text/plain",
                use_container_width=True
                
            )
        
        with col2:
            pdf_data = generate_pdf_download(
                st.session_state.current_summary,
                st.session_state.current_filename
            )
            st.download_button(
                "📕 Download PDF",
                pdf_data,
                file_name=f"{st.session_state.current_filename}_summary.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        
        with col3:
            docx_data = generate_docx_download(
                st.session_state.current_summary,
                st.session_state.current_filename
            )
            st.download_button(
                "📘 Download DOCX",
                docx_data,
                file_name=f"{st.session_state.current_filename}_summary.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True
            )
        
        # Chat Interface
        st.markdown("---")
        st.subheader("💬 Chat with Document")
        st.info("Ask questions about the document. The system will search for relevant sentences using keyword matching.")
        
        # Display chat history
        for msg in st.session_state.chat_history:
            if msg['role'] == 'user':
               st.markdown(f'<div class="chat-message user-message"><strong>You:</strong> {msg["content"]}</div>', unsafe_allow_html=True)
            else:
              st.markdown(f'<div class="chat-message assistant-message"><strong>Assistant:</strong> {msg["content"]}</div>', unsafe_allow_html=True)
        
        # Chat input
        user_question = st.text_input("Ask a question about the document:", key="chat_input")
        
        col1, col2 = st.columns([1, 5])
        with col1:
            if st.button("Send", use_container_width=True):
                if user_question:
                    # Find relevant sentences
                    relevant = find_relevant_sentences(st.session_state.current_text, user_question)
                    
                    if relevant:
                        response = "Based on the document, here are the relevant findings:\n\n" + "\n\n".join(relevant)
                    else:
                        response = "I couldn't find specific information about that in the document. Try using different keywords or asking about the main topics."
                    
                    # Update chat history
                    st.session_state.chat_history.append({
                        'role': 'user',
                        'content': user_question
                    })
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': response
                    })
                    
                    # Update database
                    if st.session_state.current_summary_id:
                        update_chat_history(
                            st.session_state.current_summary_id,
                            st.session_state.chat_history
                        )
                    
                    st.rerun()
    
    # ---------------------------
    # Display Page-wise Summaries (if generated)
    # ---------------------------
    if st.session_state.pagewise_summaries:
        st.markdown("---")
        st.subheader("📑 Page-wise Summaries")
        
        # Buttons to download the combined page-wise summary
        combined_text_parts = []
        for item in st.session_state.pagewise_summaries:
            header = f"Page {item['page']}\n" + ("-" * 20)
            combined_text_parts.append(header)
            combined_text_parts.append(item['summary'] + "\n")
        combined_text = "\n\n".join(combined_text_parts)
        combined_title = f"{st.session_state.current_filename}_pagewise_summary"
        
        col_a, col_b, col_c = st.columns([1,1,1])
        with col_a:
            txt_buf = generate_txt_download(combined_text, combined_title)
            st.download_button(
                "📄 Download Combined TXT",
                txt_buf,
                file_name=f"{combined_title}.txt",
                mime="text/plain"
            )
        with col_b:
            pdf_buf = generate_pdf_download(combined_text, combined_title)
            st.download_button(
                "📕 Download Combined PDF",
                pdf_buf,
                file_name=f"{combined_title}.pdf",
                mime="application/pdf"
            )
        with col_c:
            docx_buf = generate_docx_download(combined_text, combined_title)
            st.download_button(
                "📘 Download Combined DOCX",
                docx_buf,
                file_name=f"{combined_title}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )
        
        st.markdown("### Page summaries")
        # Show each page summary in an expander with per-page download buttons
        for item in st.session_state.pagewise_summaries:
            with st.expander(f"📘 Page {item['page']}", expanded=False):
                st.markdown(f"<div class='summary-box'>{item['summary']}</div>", unsafe_allow_html=True)
                # Per-page downloads
                per_title = f"{st.session_state.current_filename}_page_{item['page']}_summary"
                per_txt = generate_txt_download(item['summary'], per_title)
                per_pdf = generate_pdf_download(item['summary'], per_title)
                per_docx = generate_docx_download(item['summary'], per_title)
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.download_button(f"📄 TXT (P{item['page']})", per_txt, file_name=f"{per_title}.txt", mime="text/plain", key=f"txt_p{item['page']}")
                with c2:
                    st.download_button(f"📕 PDF (P{item['page']})", per_pdf, file_name=f"{per_title}.pdf", mime="application/pdf", key=f"pdf_p{item['page']}")
                with c3:
                    st.download_button(f"📘 DOCX (P{item['page']})", per_docx, file_name=f"{per_title}.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"docx_p{item['page']}")
                
                

# ---------------------------
# TAB 2: History
# ---------------------------
#with tab2:
    
# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>Made with ❤️ using Streamlit • "
    "Algorithmic summarization with TF-IDF • Summary scales with page count</div>",
    unsafe_allow_html=True
)
