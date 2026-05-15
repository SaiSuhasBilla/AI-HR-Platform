import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
import os
import pdfplumber

from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import random

# --- DEEP LEARNING IMPORTS ---
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util

# --- 1. CONFIGURATION ---
st.set_page_config(page_title="AI HR Platform", layout="wide")

try:
    nltk.data.find('corpora/wordnet')
    wordnet.ensure_loaded()
except LookupError:
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('punkt')
    nltk.download('stopwords')

# --- 2. UTILITY FUNCTIONS ---
def clean_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'(\d+)', r' \1 ', text)
    text = re.sub(r'([^\w\s])', r' \1 ', text)
    text = re.sub('http\S+\s*', ' ', text)
    text = re.sub('RT|cc', ' ', text)
    text = re.sub('#\S+', '', text)
    text = re.sub('@\S+', '  ', text)
    text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', text)
    text = re.sub(r'[^\x00-\x7f]',r' ', text) 
    text = re.sub('\s+', ' ', text)
    tokens = nltk.word_tokenize(text)
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(cleaned_tokens)

def clean_for_grading(text):
    if not text: return ""
    unsafe_stops = set(stopwords.words('english'))
    safe_stops = unsafe_stops - {"not", "no", "nor", "doesn't", "isn't", "wasn't", "shouldn't", "wouldn't", "couldn't", "won't", "can't", "don't"}
    words = nltk.word_tokenize(text.lower())
    important_words = [w for w in words if w.isalnum() and w not in safe_stops]
    return " ".join(important_words)

# --- UPGRADED PDF EXTRACTOR ---
def extract_text_from_pdf(uploaded_file):
    text = ""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
    return text

# --- DATABASE FUNCTION ---
def save_to_leaderboard(name, role, resume_score, interview_score):
    file_path = "leaderboard.csv"
    data = {
        "Candidate Name": [name],
        "Predicted Role": [role],
        "Resume Match %": [round(resume_score, 1)],
        "Interview Score %": [round(interview_score, 1)]
    }
    df_new = pd.DataFrame(data)
    
    if os.path.exists(file_path):
        df_existing = pd.read_csv(file_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_combined.to_csv(file_path, index=False)
    else:
        df_new.to_csv(file_path, index=False)

# --- 3. ML MODEL ENGINE (The Screener) ---
class ResumeScreenerModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        self.category_skills_map = {} 
        self.verified_skills_db = {
            "python", "r", "pandas", "numpy", "scikit", "sklearn", "matplotlib", "seaborn",
            "tensorflow", "keras", "pytorch", "opencv", "nlp", "nltk", "spacy", "deep learning",
            "machine learning", "neural networks", "random forest", "xgboost", "decision tree",
            "regression", "clustering", "statistics", "data analysis", "big data", "spark", "hadoop",
            "java", "c++", "c#", ".net", "javascript", "typescript", "html", "css", "react", 
            "angular", "vue", "node", "express", "django", "flask", "fastapi", "spring boot", 
            "sql", "mysql", "postgresql", "mongodb", "cassandra", "redis", "oracle", "sap", "sap hana",
            "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "git", "github", "gitlab", 
            "jira", "linux", "unix", "bash", "tableau", "power bi", "excel", "snowflake", "databricks"
        }

    def train(self, csv_file):
        try:
            df = pd.read_csv(csv_file)
            df['Cleaned_Resume'] = df['Resume'].apply(clean_text)
            X = self.vectorizer.fit_transform(df['Cleaned_Resume'])
            y = df['Category']
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            self.classifier.fit(X_train, y_train)
            
            unique_categories = df['Category'].unique()
            for cat in unique_categories:
                cat_indices = df[df['Category'] == cat].index
                cat_vectors = X[cat_indices]
                avg_vector = np.asarray(cat_vectors.mean(axis=0)).flatten()
                top_indices = avg_vector.argsort()[::-1][:100]
                feature_names = self.vectorizer.get_feature_names_out()
                valid_skills = [feature_names[idx] for idx in top_indices if feature_names[idx] in self.verified_skills_db]
                self.category_skills_map[cat] = set(valid_skills)

            self.is_trained = True
            return accuracy_score(y_test, self.classifier.predict(X_test)), list(unique_categories)
        except Exception as e: return None, str(e)

    def extract_experience(self, text):
        text_lower = text.lower()
        if "experience" not in text_lower and "work history" not in text_lower: return 0.0
        if "fresher" in text_lower or "fresh graduate" in text_lower: return 0.0
        pattern = r'(\d+(?:\.\d+)?)\+?\s?(?:year|yr)s?'
        matches = list(re.finditer(pattern, text_lower))
        valid_years = []
        for match in matches:
            years_val = float(match.group(1))
            context_window = text_lower[max(0, match.start()-50):match.start()]
            if not any(k in context_window for k in ["degree", "b.tech", "m.tech", "btech", "mtech", "education", "college", "university"]):
                if years_val < 40: valid_years.append(years_val)
        return max(valid_years) if valid_years else 0.0

    def extract_project_score(self, text):
        score = 0
        text_lower = text.lower()
        project_count = text_lower.count("project")
        if project_count >= 3: score += 0.6
        elif project_count >= 1: score += 0.3
        if "github" in text_lower or "gitlab" in text_lower: score += 0.4
        return min(score, 1.0)

    def predict(self, resume_text):
        if not self.is_trained: return "Model not trained", 0.0, "", "Unknown", []
        cleaned = clean_text(resume_text)
        vector = self.vectorizer.transform([cleaned])
        category = self.classifier.predict(vector)[0]
        
        ideal_skills = self.category_skills_map.get(category, set())
        
        matched_skills = []
        partial_matches = []

        for skill in ideal_skills:
            if skill in cleaned:
                matched_skills.append(skill)
            else:
                # partial word matching
                for word in skill.split():
                    if word in cleaned:
                        partial_matches.append(skill)
                        break

        # Better weighted score
        exact_score = len(matched_skills) * 1.0
        partial_score = len(partial_matches) * 0.5
        total_skill_score = exact_score + partial_score

        # Easier scaling
        skill_score = min(total_skill_score / 5, 1.0) if ideal_skills else 0.0
        
        proj_score = self.extract_project_score(resume_text)
        years = self.extract_experience(resume_text)
        
        if years < 1:
            level = "Fresher / Entry Level"
            conf = (skill_score * 0.80) + (proj_score * 0.20)
        else:
            level = f"{years} Years Experience"
            conf = (
                (skill_score * 0.70)
                + (min(years / 3.0, 1.0) * 0.20)
                + (proj_score * 0.10)
            )
        
        return category, conf, cleaned, level, matched_skills

    def recommend_skills(self, category, cleaned_text):
        if not self.is_trained: return []
        ideal_skills = self.category_skills_map.get(category, set())
        return [s for s in ideal_skills if s not in cleaned_text][:7]

# --- 4. THE RECRUITER CHATBOT (BERT Large) ---
class RecruiterChatbot:
    def __init__(self):
        self.qa_model = pipeline("question-answering", model="bert-large-uncased-whole-word-masking-finetuned-squad")
        self.resume_text = ""
        
    def set_context(self, text): 
        self.resume_text = text
        
    def query(self, user_question):
        if not self.resume_text: return "Please upload a resume first."
        try:
            res = self.qa_model(question=user_question, context=self.resume_text)
            if res['score'] < 0.05: 
                return "I couldn't find a confident answer in the text. Try rephrasing."
            return f"**Extracted Answer:** {res['answer']}\n\n*(AI Confidence: {res['score']*100:.1f}%)*"
        except Exception as e: 
            return f"Error: {str(e)}"

# --- 5. THE CANDIDATE INTERVIEWER (Sentence Transformers) ---
class CandidateInterviewer:
    def __init__(self):
        self.grader_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.found_skills = []
        
        # Comprehensive, simplified question bank (4 Questions per Topic)
        self.q_bank = {
            # --- LANGUAGES ---
            "python": [
                {"q": "What is the difference between a list and a tuple?", "a": "A list can be changed or modified, while a tuple is fixed and cannot be changed after creation."},
                {"q": "What is a dictionary in Python?", "a": "A dictionary is a collection of data stored as key-value pairs, allowing for fast lookups."},
                {"q": "What are decorators in Python?", "a": "Decorators allow you to wrap a function to modify its behavior without permanently changing its source code."},
                {"q": "How is memory managed in Python?", "a": "Python uses a private heap managed by an automatic garbage collector utilizing reference counting."}
            ],
            "java": [
                {"q": "What is the difference between JDK and JRE?", "a": "The JDK contains tools to write and compile Java code, while the JRE is just the environment used to run existing Java applications."},
                {"q": "What is Object-Oriented Programming (OOP)?", "a": "OOP is a programming model based on 'objects' which contain data and methods. Key concepts include inheritance, encapsulation, and polymorphism."},
                {"q": "What is the difference between an Interface and an Abstract Class?", "a": "An interface can only have abstract methods and supports multiple inheritance, while an abstract class can have concrete methods but only single inheritance."},
                {"q": "How does Garbage Collection work in Java?", "a": "It automatically identifies and deletes objects in memory that are no longer being referenced by the program to free up space."}
            ],
            "c++": [
                {"q": "What is a pointer?", "a": "A pointer is a variable that stores the direct memory address of another variable."},
                {"q": "What is a virtual function?", "a": "A virtual function is a member function in a base class that you redefine in a derived class to achieve polymorphism."},
                {"q": "Explain Pass by Value vs. Pass by Reference.", "a": "Pass by value creates a copy of the variable, while pass by reference passes the actual memory address, so changes affect the original variable."},
                {"q": "What is a constructor?", "a": "A constructor is a special member function automatically called when an object of a class is created, used to initialize values."}
            ],
            "javascript": [
                {"q": "What is the DOM?", "a": "The Document Object Model (DOM) is an interface that represents the web page as a tree of objects so code can modify it."},
                {"q": "Explain the difference between 'let' and 'const'.", "a": "'let' allows you to declare variables that can be reassigned later, while 'const' is used for variables that should never change."},
                {"q": "What is a Promise in JavaScript?", "a": "A Promise is an object representing the eventual completion or failure of an asynchronous operation."},
                {"q": "What is a closure?", "a": "A closure is a feature where an inner function has access to the outer function's variables, even after the outer function has finished executing."}
            ],
            "html": [
                {"q": "What is the purpose of HTML?", "a": "HTML provides the basic structure and content of a webpage using elements and tags."},
                {"q": "What is the difference between inline and block-level elements?", "a": "Block elements start on a new line and take up the full width, while inline elements only take up as much width as necessary."},
                {"q": "What are semantic HTML tags?", "a": "Semantic tags like header, article, and footer clearly describe their meaning to both the browser and the developer."},
                {"q": "What is Local Storage?", "a": "Local storage is a web storage object that allows JavaScript to store data in the browser with no expiration date."}
            ],
            "css": [
                {"q": "What is a CSS class selector?", "a": "A class selector finds elements with a specific class attribute and applies visual styles to them, starting with a period."},
                {"q": "Explain the CSS Box Model.", "a": "The box model wraps every HTML element and consists of margins, borders, padding, and the actual content."},
                {"q": "What is the difference between Flexbox and Grid?", "a": "Flexbox is designed for one-dimensional layouts in a single row or column, while Grid is for two-dimensional layouts using both rows and columns."},
                {"q": "What are media queries?", "a": "Media queries are used in responsive design to apply different CSS styles depending on the device's screen size."}
            ],
            
            # --- WEB FRAMEWORKS ---
            "react": [
                {"q": "What is a component in React?", "a": "A component is a reusable, independent piece of UI that returns HTML code to build the user interface."},
                {"q": "What is the useState hook?", "a": "useState is a hook that allows you to add and track dynamic data or variables inside a functional component."},
                {"q": "What is the Virtual DOM?", "a": "It is a lightweight copy of the actual DOM. React updates the virtual DOM first, compares it to the real one, and only re-renders the changed parts."},
                {"q": "Explain props vs. state.", "a": "Props are read-only data passed from a parent to a child component, while state is local data managed within the component itself."}
            ],
            "node": [
                {"q": "What is Node.js?", "a": "Node.js is a runtime environment that allows you to run JavaScript code on the backend server, rather than just in the browser."},
                {"q": "What is the Event Loop?", "a": "The event loop is what allows Node.js to perform non-blocking I/O operations despite being single-threaded."},
                {"q": "What is NPM?", "a": "NPM is the Node Package Manager, used to install, share, and manage third-party libraries and dependencies."},
                {"q": "What is 'callback hell'?", "a": "It is a situation where multiple nested callbacks make the code difficult to read and maintain, usually solved using Promises or async/await."}
            ],
            "django": [
                {"q": "What architecture does Django follow?", "a": "Django follows the Model-View-Template (MVT) architecture to separate the database logic, UI, and backend control flow."},
                {"q": "What is the Django ORM?", "a": "The Object-Relational Mapper allows developers to interact with the database using Python code instead of writing raw SQL queries."},
                {"q": "What do the makemigrations and migrate commands do?", "a": "Makemigrations creates a file recording changes to your database models, and migrate actually applies those changes to the database."},
                {"q": "What is the Django Admin interface?", "a": "It is a built-in, automatically generated web interface that allows authorized users to manage database records easily."}
            ],
            
            # --- DATA SCIENCE & LIBRARIES ---
            "pandas": [
                {"q": "What is a DataFrame?", "a": "A DataFrame is a two-dimensional labeled data structure with columns and rows, similar to a spreadsheet or SQL table."},
                {"q": "How do you handle missing values in Pandas?", "a": "Missing values can be handled by dropping the rows using dropna, or filling them with a default value using fillna."},
                {"q": "What is the difference between loc and iloc?", "a": "'loc' selects rows and columns by their labels or names, while 'iloc' selects them by their integer index positions."},
                {"q": "How do you combine two DataFrames?", "a": "You can combine them using the merge() function for database-style joins, or the concat() function to stack them."}
            ],
            "numpy": [
                {"q": "Why use NumPy arrays instead of Python lists?", "a": "NumPy arrays are much faster, use less memory, and provide convenient mathematical functions for large matrix operations."},
                {"q": "What is broadcasting in NumPy?", "a": "Broadcasting is how NumPy handles arrays with different shapes during arithmetic operations, stretching the smaller array to match the larger one."},
                {"q": "What does the shape attribute do?", "a": "The shape attribute returns a tuple representing the dimensions of the array, like rows and columns."},
                {"q": "What is vectorization?", "a": "Vectorization replaces explicit loops with array operations, making mathematical calculations significantly faster."}
            ],

            # --- MACHINE LEARNING & AI ---
            "machine learning": [
                {"q": "Explain the difference between supervised and unsupervised learning.", "a": "Supervised learning uses labeled data to predict outcomes, while unsupervised learning finds hidden patterns in unlabeled data."},
                {"q": "What is overfitting?", "a": "Overfitting happens when a model learns the training data too perfectly, including the noise, causing it to perform poorly on new, unseen data."},
                {"q": "Explain the Bias-Variance Tradeoff.", "a": "It is the balance between a model being too simple (high bias) and being too complex and sensitive to noise (high variance)."},
                {"q": "What is Cross-Validation?", "a": "It is a technique to evaluate a model by splitting the data into multiple folds, training and testing on different chunks to ensure it generalizes well."}
            ],
            "deep learning": [
                {"q": "What is an activation function?", "a": "An activation function decides whether a neuron should fire or not, adding non-linearity to the network so it can learn complex patterns."},
                {"q": "What is the difference between CNNs and RNNs?", "a": "CNNs are primarily used for grid-like data like images, while RNNs are used for sequential data like text or time series."},
                {"q": "What is an epoch?", "a": "An epoch is one complete pass of the entire training dataset through the neural network."},
                {"q": "What is dropout?", "a": "Dropout is a regularization technique where randomly selected neurons are ignored during training to prevent overfitting."}
            ],
            "nlp": [
                {"q": "What is tokenization?", "a": "Tokenization is the process of breaking down a large paragraph of text into smaller, individual pieces like words or sentences."},
                {"q": "Explain the difference between stemming and lemmatization.", "a": "Stemming chops off the ends of words to find the root, while lemmatization uses vocabulary rules to return the proper dictionary form of the word."},
                {"q": "What are stop words?", "a": "Stop words are common words like 'the', 'is', and 'in' that are often removed before processing because they carry very little meaningful information."},
                {"q": "What is TF-IDF?", "a": "It is a statistical measure that evaluates how relevant a word is to a document within a larger collection of documents."}
            ],

            # --- DATABASES ---
            "sql": [
                {"q": "Explain the difference between INNER JOIN and LEFT JOIN.", "a": "Inner join returns only matching rows from both tables. Left join returns all rows from the left table and matched rows from the right."},
                {"q": "What is a primary key?", "a": "A primary key is a unique identifier for a specific record in a database table that cannot be null."},
                {"q": "What is the GROUP BY statement used for?", "a": "It is used in collaboration with aggregate functions like COUNT or SUM to group rows that have the same values into summary rows."},
                {"q": "What is database normalization?", "a": "Normalization is the process of organizing data to reduce redundancy and improve data integrity across tables."}
            ],
            "mongodb": [
                {"q": "How does MongoDB store data?", "a": "MongoDB is a NoSQL database that stores data in flexible, JSON-like documents instead of strict tables and rows."},
                {"q": "What is a Collection in MongoDB?", "a": "A collection is a grouping of MongoDB documents, equivalent to a table in a relational database."},
                {"q": "What is the _id field?", "a": "The _id field is a mandatory, unique identifier automatically generated for every document in MongoDB."},
                {"q": "How do you retrieve data in MongoDB?", "a": "You use the find() method to query and return documents from a collection."}
            ],

            # --- DEVOPS & CLOUD ---
            "aws": [
                {"q": "What is Amazon S3?", "a": "Amazon S3 is a highly scalable cloud storage service used to safely store and retrieve files, images, and backups."},
                {"q": "What is an EC2 instance?", "a": "An EC2 instance is a virtual server in the cloud that allows you to run applications and scale computing power on demand."},
                {"q": "What is AWS IAM?", "a": "Identity and Access Management (IAM) controls who is authenticated and authorized to use AWS resources."},
                {"q": "What is AWS Lambda?", "a": "Lambda is a serverless compute service that runs your code in response to events without requiring you to manage servers."}
            ],
            "docker": [
                {"q": "What is a Docker container?", "a": "A container is a lightweight, standalone package that includes everything needed to run a piece of software, including the code, libraries, and settings."},
                {"q": "What is a Dockerfile?", "a": "A Dockerfile is a text document containing instructions on how to build a Docker image layer by layer."},
                {"q": "What is the difference between an Image and a Container?", "a": "An image is an immutable blueprint or template, while a container is a running instance of that image."},
                {"q": "What is Docker Compose?", "a": "Docker Compose is a tool used to define and run multi-container applications using a single YAML file."}
            ],
            "git": [
                {"q": "What is the difference between git pull and git fetch?", "a": "Git fetch downloads new changes from the remote server, while git pull downloads the changes and immediately merges them into your local files."},
                {"q": "What is a merge conflict?", "a": "A merge conflict occurs when two branches change the exact same lines of code, requiring the developer to manually choose which change to keep."},
                {"q": "What does 'git commit' do?", "a": "It saves a snapshot of your staged changes to the local repository's history."},
                {"q": "What is a Git branch?", "a": "A branch is an independent line of development that allows you to work on features without affecting the main codebase."}
            ],
            
            # --- FALLBACK ---
            "general": [
                {"q": "Describe the architecture of your most recent project.", "a": "The project used a client-server architecture with a distinct frontend interface, a backend API handling logic, and a database for persistent storage."},
                {"q": "How do you approach writing unit tests?", "a": "I write tests that cover edge cases and typical user flows. I isolate components using mocks and stubs to verify behavior."},
                {"q": "How do you approach debugging a difficult error?", "a": "I read the error logs to isolate the line of code, reproduce the issue consistently, use print statements or a debugger, and consult documentation."},
                {"q": "How do you stay updated with new technologies?", "a": "I regularly read technical blogs, contribute to personal projects, read official documentation, and follow industry leaders."}
            ]
        }

        # Map common aliases so we don't have to write duplicate questions
        self.q_bank["sklearn"] = self.q_bank["machine learning"]
        self.q_bank["scikit"] = self.q_bank["machine learning"]
        self.q_bank["keras"] = self.q_bank["deep learning"]
        self.q_bank["tensorflow"] = self.q_bank["deep learning"]
        self.q_bank["pytorch"] = self.q_bank["deep learning"]
        self.q_bank["github"] = self.q_bank["git"]
        self.q_bank["gitlab"] = self.q_bank["git"]
        self.q_bank["mysql"] = self.q_bank["sql"]
        self.q_bank["postgresql"] = self.q_bank["sql"]
        self.q_bank["azure"] = self.q_bank["aws"]
        self.q_bank["gcp"] = self.q_bank["aws"]
        self.q_bank["data analysis"] = self.q_bank["pandas"]

    def extract_skills_for_interview(self, text):
        text_lower = text.lower()
        self.found_skills = [skill for skill in self.q_bank.keys() if skill in text_lower and skill != "general"]

    def generate_interview_set(self):
        # If no specific skills are found, pull up to 5 general questions
        if not self.found_skills:
            sample_size = min(5, len(self.q_bank["general"]))
            selected = random.sample(self.q_bank["general"], sample_size)
            return [{"skill": "general", "q": qa["q"], "a": qa["a"]} for qa in selected]

        # Step 1: Pool all possible questions from the candidate's matched skills
        all_possible_questions = []
        for skill in self.found_skills:
            for qa in self.q_bank[skill]:
                all_possible_questions.append({"skill": skill, "q": qa["q"], "a": qa["a"]})
                
        # Step 2: Randomly select exactly 5 questions from the giant pool
        # (Using min() just in case their resume only triggered 3 or 4 total questions)
        sample_size = min(5, len(all_possible_questions))
        selected_questions = random.sample(all_possible_questions, sample_size)
        
        return selected_questions

    def grade_answer(self, candidate_answer, golden_answer):
        clean_golden = clean_for_grading(golden_answer)
        clean_cand = clean_for_grading(candidate_answer)
        if len(clean_cand.split()) < 2: return 0.0, "❌ Fail: Answer too short or lacks technical substance."

        golden_vec = self.grader_model.encode(clean_golden)
        cand_vec = self.grader_model.encode(clean_cand)
        
        semantic_score = util.cos_sim(golden_vec, cand_vec).item() * 100

        golden_keywords = set(clean_golden.split())
        candidate_keywords = set(clean_cand.split())

        keyword_overlap = len(golden_keywords.intersection(candidate_keywords))
        keyword_bonus = keyword_overlap * 2

        score = semantic_score + keyword_bonus
        
        length_bonus = min(len(clean_cand.split()) * 0.5, 10)
        score += length_bonus
        score = min(score, 100)
        
        if score >= 65:
            return min(score + 15, 100), "✅ Pass: Strong conceptual understanding."
        elif score >= 40:
            boosted = score + 20
            return min(boosted, 100), "⚠️ Partial: Good idea but explanation could be clearer."
        elif score >= 25:
            boosted = score + 15
            return min(boosted, 100), "⚠️ Partial: Some relevant concepts identified."
        else:
            return score, "❌ Fail: Answer lacks the core technical concept."


# --- 6. STREAMLIT UI (WITH ROLE TOGGLE & SKILL ANALYSIS) ---
def main():
    if 'user_role' not in st.session_state: st.session_state.user_role = None
    if 'screener' not in st.session_state: st.session_state.screener = ResumeScreenerModel()
    if 'recruiter_bot' not in st.session_state: st.session_state.recruiter_bot = RecruiterChatbot()
    if 'interviewer_bot' not in st.session_state: st.session_state.interviewer_bot = CandidateInterviewer()
    
    if 'interview_set' not in st.session_state: st.session_state.interview_set = []
    if 'current_candidate_name' not in st.session_state: st.session_state.current_candidate_name = "Unknown"
    if 'current_role' not in st.session_state: st.session_state.current_role = "Unknown"
    if 'current_resume_score' not in st.session_state: st.session_state.current_resume_score = 0.0
    if 'interview_completed' not in st.session_state: st.session_state.interview_completed = False

    # --- THE LOGIN SCREEN ---
    if st.session_state.user_role is None:
        st.title("Welcome to the AI HR Platform")
        st.markdown("### Please select your role to continue:")
        st.write("---")
        
        col1, col2 = st.columns(2)
        with col1:
            st.info("👔 **For HR Professionals**\n\nUpload resumes, screen candidates, and view the leaderboard.")
            if st.button("Log in as HR Recruiter", use_container_width=True):
                st.session_state.user_role = "HR"
                st.rerun()
                
        with col2:
            st.success("💻 **For Job Applicants**\n\nTake your customized technical assessment.")
            if st.button("Log in as Candidate", use_container_width=True):
                st.session_state.user_role = "Candidate"
                st.rerun()
                
        return 

    # --- SHARED SIDEBAR ---
    st.sidebar.title("⚙️ Control Panel")
    st.sidebar.markdown(f"**Current Role:** {st.session_state.user_role}")
    if st.sidebar.button("🚪 Logout / Switch Role", use_container_width=True):
        st.session_state.user_role = None
        st.rerun()
    st.sidebar.divider()

    # ==========================================
    #             THE HR EXPERIENCE
    # ==========================================
    if st.session_state.user_role == "HR":
        
        if not st.session_state.screener.is_trained:
            csv_filename = "ressume.csv"
            if os.path.exists(csv_filename):
                with st.spinner(f"Training Random Forest from {csv_filename}..."):
                    acc, cats = st.session_state.screener.train(csv_filename)
                    if acc: st.sidebar.success(f"✅ Model Auto-Trained! Accuracy: {acc*100:.1f}%")
            else:
                st.sidebar.error(f"⚠️ Error: Could not find '{csv_filename}'. Please ensure it is in your folder.")
        else:
            st.sidebar.success("✅ ML Model is trained and ready!")

        st.title("👔 HR Recruiter Dashboard")
        tab1, tab2 = st.tabs(["📄 Resume Screener", "🏆 Leaderboard"])
        
        with tab1:
            st.markdown("Upload a candidate's resume to parse data and prepare their test.")
            col1, col2 = st.columns([1, 1])
            
            with col1:
                candidate_name = st.text_input("Candidate Name:", placeholder="e.g. John Doe")
                resume_pdf = st.file_uploader("Upload Candidate PDF", type=['pdf'])
                
                if resume_pdf:
                    extracted_text = extract_text_from_pdf(resume_pdf)
                    st.success("Resume Parsed Using pdfplumber!")
                    st.session_state.recruiter_bot.set_context(extracted_text)
                    st.session_state.interviewer_bot.extract_skills_for_interview(extracted_text)
                    
                    st.session_state.current_candidate_name = candidate_name if candidate_name else "Anonymous"
                    st.session_state.interview_completed = False 
                    
                    if st.button("✅ Generate Interview for Candidate", type="primary"):
                        st.session_state.interview_set = st.session_state.interviewer_bot.generate_interview_set()
                        st.success(f"Test generated! You can now logout and let {st.session_state.current_candidate_name} log in.")

            with col2:
                if resume_pdf:
                    role, conf, cleaned_text, level, matched_skills = st.session_state.screener.predict(extracted_text)
                    st.session_state.current_role = role
                    st.session_state.current_resume_score = conf * 100
                    
                    st.subheader("📊 Screening Report")
                    st.metric("Predicted Role", role)
                    st.metric("Total Match Score", f"{st.session_state.current_resume_score:.1f}%")
                    st.info(f"Candidate Level: **{level}**")
                    
                    st.write("---")
                    st.markdown("### 🛠️ Skill Analysis")
                    
                    if matched_skills: 
                        formatted_matched = [s.title() for s in matched_skills]
                        st.success(f"**✅ Matched Skills:** {', '.join(formatted_matched)}")
                    else:
                        st.error("**❌ No core skills matched for this role.**")
                        
                    missing_skills = st.session_state.screener.recommend_skills(role, cleaned_text)
                    if missing_skills: 
                        formatted_missing = [s.title() for s in missing_skills]
                        st.warning(f"**⚠️ Missing Skills:** {', '.join(formatted_missing)}")
            
            if resume_pdf:
                st.divider()
                st.subheader("🤖 Ask the Resume (BERT Large)")
                recruiter_q = st.text_input("Ask a factual question:")
                if recruiter_q:
                    with st.spinner("Searching..."): 
                        st.markdown(st.session_state.recruiter_bot.query(recruiter_q))

        with tab2:
            st.subheader("🏆 Candidate Leaderboard")
            file_path = "leaderboard.csv"
            if os.path.exists(file_path):
                df_leaderboard = pd.read_csv(file_path)
                df_leaderboard = df_leaderboard.sort_values(by="Interview Score %", ascending=False).reset_index(drop=True)
                
                st.dataframe(
                    df_leaderboard,
                    column_config={
                        "Resume Match %": st.column_config.ProgressColumn("Resume Match %", format="%f", min_value=0, max_value=100),
                        "Interview Score %": st.column_config.ProgressColumn("Interview Score %", format="%f", min_value=0, max_value=100)
                    },
                    use_container_width=True
                )
                if st.button("🗑️ Clear Leaderboard Data"):
                    os.remove(file_path)
                    st.rerun()
            else:
                st.info("No candidates on the leaderboard yet.")

    # ==========================================
    #           THE CANDIDATE EXPERIENCE
    # ==========================================
    elif st.session_state.user_role == "Candidate":
        st.title("💻 Technical Assessment Portal")
        
        if not st.session_state.interview_set:
            st.warning("⚠️ There is no assessment assigned to you yet. Please ask your HR recruiter to upload your resume and generate your test.")
        elif st.session_state.interview_completed:
            st.success("🎉 You have already completed your assessment. Thank you for your time!")
        else:
            st.subheader(f"Welcome, {st.session_state.current_candidate_name}!")
            st.markdown("Please answer the following technical questions based on your resume.")
            st.divider()
            
            with st.form("interview_form"):
                user_answers = []
                for i, qa_dict in enumerate(st.session_state.interview_set):
                    st.info(f"**Topic:** {qa_dict['skill'].upper()}")
                    st.write(f"**Q{i+1}:** {qa_dict['q']}")
                    ans = st.text_area("Your Answer:", key=f"q_{i}", height=100)
                    user_answers.append(ans)
                    st.write("---")
                    
                submitted = st.form_submit_button("Submit Assessment", type="primary")
                
                if submitted:
                    st.success("Test Submitted! Grading in progress...")
                    total_score = 0
                    
                    for i, qa_dict in enumerate(st.session_state.interview_set):
                        score, feedback = st.session_state.interviewer_bot.grade_answer(user_answers[i], qa_dict['a'])
                        total_score += score
                        st.write(f"✅ Question {i+1} recorded.")
                    
                    final_grade = total_score / len(st.session_state.interview_set)
                    
                    save_to_leaderboard(
                        st.session_state.current_candidate_name, 
                        st.session_state.current_role, 
                        st.session_state.current_resume_score, 
                        final_grade
                    )
                    st.session_state.interview_completed = True
                    st.balloons()
                    st.success("Assessment Complete! Your results have been sent to HR.")
                    
if __name__ == "__main__":
    main()
