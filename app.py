import os
import re
import uuid
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import pytesseract
from underwriting_graph import graph
from PIL import Image
from pdf2image import convert_from_bytes
from rag_helper import retrieve_answer


# --------------------------------------------------
# Configuration
# --------------------------------------------------
st.set_page_config(page_title="AI Credit Underwriting", layout="wide")

# Prefer environment variables so these paths can be changed on another computer.
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Poppler path — update if your bin folder is elsewhere
POPPLER_PATH = os.getenv(
    "POPPLER_PATH",
    r"C:\Users\Vijay Ram Reddy\Downloads\Release-26.09.0-0\poppler-26.09.0\Library\bin",
)

if Path(TESSERACT_PATH).exists():
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
else:
    pytesseract.pytesseract.tesseract_cmd = "tesseract"

# Model files
MODEL_PATH = Path("credit_model.pkl")
FEATURES_PATH = Path("feature_columns.pkl")


try:
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
except Exception as exc:
    st.error(
        "Could not load the model files. Place credit_model.pkl and "
        f"feature_columns.pkl in the app folder. Details: {exc}"
    )
    st.stop()


# --------------------------------------------------
# Utility functions
# --------------------------------------------------
def send_decision_email(to_email, applicant_name, decision, details):
    """Display a simulated email; this function does not send real email."""
    st.info(
        f"""📧 **SIMULATION ONLY**

- **To:** {to_email}
- **Applicant:** {applicant_name}
- **Decision:** {decision.upper()}
- **Details:** {details}
"""
    )


def is_valid_phone(phone):
    return bool(
        re.fullmatch(r"[6-9]\d{9}", phone)
        and phone not in {"0000000000", "9999999999"}
    )



def is_valid_email(email):
    return bool(
        re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", email)
    )


def extract_text_from_file(uploaded_file):
    """Extract text from an image or PDF using Tesseract OCR."""

    if uploaded_file.name.lower().endswith(".pdf"):
        pdfinfo = Path(POPPLER_PATH) / "pdfinfo.exe"

        if not pdfinfo.exists():
            raise FileNotFoundError(
                f"Poppler not found. Expected pdfinfo.exe at: {pdfinfo}"
            )

        pages = convert_from_bytes(
            uploaded_file.getvalue(),
            dpi=300,
            poppler_path=POPPLER_PATH,
        )

        return "\n".join(
            pytesseract.image_to_string(page) for page in pages
        )

    with Image.open(uploaded_file) as image:
        return pytesseract.image_to_string(image)



def build_model_input(user_data):
    """Build the model row and align it to the saved training columns.

    IMPORTANT: The feature names and categorical values must match the
    dataset used to train credit_model.pkl.
    """
    raw_input = pd.DataFrame(
        [
            {
                "person_age": user_data.get("applicant_age", 25),
                "person_income": user_data.get("income_annum", 0),
                "person_home_ownership": user_data.get("residence_type", "Owned"),
                "person_emp_length": user_data.get("employment_years", 5),
                "loan_intent": user_data.get("loan_intent", "PERSONAL"),
                "loan_grade": user_data.get("loan_grade", "B"),
                "loan_amnt": user_data.get("loan_amount", 10000),
                "loan_int_rate": user_data.get("loan_interest", 10.0),
                "loan_percent_income": user_data.get("loan_percent_income", 0),
                "cb_person_default_on_file": user_data.get(
                    "default_on_file", "N"
                ),
                "cb_person_cred_hist_length": user_data.get(
                    "credit_history_years", 5
                ),
            }
        ]
    )

    encoded_input = pd.get_dummies(raw_input)
    encoded_input = encoded_input.reindex(columns=feature_columns, fill_value=0)
    return encoded_input


def get_positive_probability(prediction_model, input_df):
    """Return the probability for class 1 when the model exposes class labels."""
    probabilities = prediction_model.predict_proba(input_df)[0]
    classes = list(getattr(prediction_model, "classes_", []))

    if 1 in classes:
        return float(probabilities[classes.index(1)])
    if True in classes:
        return float(probabilities[classes.index(True)])

    # Fallback only for models whose second probability is known to represent
    # the positive/approval class.
    if len(probabilities) >= 2:
        return float(probabilities[1])

    raise ValueError("The model did not return a probability for the positive class.")


# --------------------------------------------------
# Session state
# --------------------------------------------------
if "current_page" not in st.session_state:
    st.session_state.current_page = 0
if "user_data" not in st.session_state:
    st.session_state.user_data = {}
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [
        {
            "role": "assistant",
            "content": "👋 Hello! Ask about loans, EMI, or credit scores.",
        }
    ]
if "last_topic" not in st.session_state:
    st.session_state.last_topic = None
if "emi_active" not in st.session_state:
    st.session_state.emi_active = False


# --------------------------------------------------
# Sidebar chatbot
# --------------------------------------------------
st.sidebar.markdown("## 🤖 AI Financial Chatbot")
def chatbot_response(user_message):
    message = user_message.lower().strip()

    greetings = {"hello", "hi", "hey", "how are you"}

    if message in greetings:
        return "👋 Hello! How can I assist you today?"

    if "emi" in message:
        st.session_state.emi_active = True
        return "📊 EMI calculator activated. Enter loan details below."

    try:
        rag_response = retrieve_answer(user_message)

        if rag_response:
            return f"📚 Loan Policy Information:\n\n{rag_response}"

    except Exception as e:
        return f"Error retrieving information: {e}"

    return "🤖 No relevant loan policy information found."



st.sidebar.markdown("### 💬 Chat History")
for chat_message in st.session_state.chat_messages:
    with st.sidebar.chat_message(chat_message["role"]):
        st.write(chat_message["content"])

with st.sidebar.form("chat_form", clear_on_submit=True):
    user_input = st.text_input("💬 Type your question")
    send_chat = st.form_submit_button("🚀 Send")

if send_chat and user_input.strip():
    st.session_state.chat_messages.append(
        {"role": "user", "content": user_input.strip()}
    )
    reply = chatbot_response(user_input)
    st.session_state.chat_messages.append(
        {"role": "assistant", "content": reply}
    )
    st.rerun()


# --------------------------------------------------
# EMI calculator
# --------------------------------------------------
if st.session_state.emi_active:
    st.sidebar.markdown("### 📊 EMI Calculator")
    emi_amount = st.sidebar.number_input(
        "Loan Amount (₹)", min_value=1000, value=500000, step=1000
    )
    emi_rate = st.sidebar.number_input(
        "Interest Rate (%)", min_value=0.0, value=10.0, step=0.1
    )
    emi_years = st.sidebar.number_input(
        "Tenure (Years)", min_value=1, value=5, step=1
    )

    if st.sidebar.button("📊 Calculate EMI"):
        monthly_rate = emi_rate / 1200
        months = int(emi_years * 12)
        if monthly_rate == 0:
            monthly_emi = emi_amount / months
        else:
            monthly_emi = (
                emi_amount
                * monthly_rate
                * (1 + monthly_rate) ** months
                / ((1 + monthly_rate) ** months - 1)
            )
        st.sidebar.success(f"📌 Monthly EMI: ₹{monthly_emi:,.2f}")

    if st.sidebar.button("🔄 Reset EMI Calculator"):
        st.session_state.emi_active = False
        st.rerun()

if st.sidebar.button("🗑 Clear Chat History"):
    st.session_state.chat_messages = []
    st.session_state.last_topic = None
    st.rerun()


# --------------------------------------------------
# Multi-page application
# --------------------------------------------------
pages = [
    "Personal Information",
    "Loan Details",
    "Upload Documents",
    "Final Decision",
]
page = pages[st.session_state.current_page]
st.title("AI Credit Underwriting System")
st.caption("Prototype only — predictions are not a real lending decision.")

user_data = st.session_state.user_data


# Personal Information
if page == "Personal Information":
    st.subheader(page)

    name = st.text_input("Applicant Name", value=user_data.get("name", ""))
    age = st.number_input(
        "Age", min_value=18, max_value=100,
        value=int(user_data.get("applicant_age", 18)),
    )
    gender_options = ["Male", "Female", "Other"]
    gender = st.selectbox(
        "Gender",
        gender_options,
        index=gender_options.index(user_data.get("gender", "Male")),
    )
    income = st.number_input(
        "Annual Income (₹)", min_value=0.0,
        value=float(user_data.get("income_annum", 0.0)),
    )
    email = st.text_input("Email Address", value=user_data.get("email", ""))
    phone = st.text_input("Phone Number", value=user_data.get("phone", ""))
    address = st.text_area(
        "Permanent Address", value=user_data.get("address", "")
    )

    if st.button("Save Personal Info"):
        if (
            name.strip()
            and income > 0
            and is_valid_email(email.strip())
            and is_valid_phone(phone.strip())
        ):
            user_data.setdefault("applicant_id", str(uuid.uuid4()))
            user_data.update(
                {
                    "name": name.strip(),
                    "applicant_age": int(age),
                    "gender": gender,
                    "income_annum": float(income),
                    "email": email.strip(),
                    "phone": phone.strip(),
                    "address": address.strip(),
                }
            )
            st.success("✅ Personal information saved.")
        else:
            st.warning("Enter a name, positive income, valid email, and valid 10-digit phone number.")

    if st.button("Next ➡", key="personal_next"):
        if not user_data.get("name") or not user_data.get("income_annum"):
            st.warning("Please save your personal information first.")
        else:
            st.session_state.current_page = 1
            st.rerun()


# Loan Details
elif page == "Loan Details":
    st.subheader(page)

    marital_options = ["Single", "Married"]
    employment_options = ["Employed", "Unemployed", "Self-Employed"]
    residence_options = ["Owned", "Rented", "Mortgaged"]
    loan_types = ["House", "Vehicle", "Education", "Gold", "Personal", "Business"]

    marital_status = st.selectbox(
        "Marital Status", marital_options,
        index=marital_options.index(user_data.get("marital_status", "Single")),
    )
    emp_status = st.selectbox(
        "Employment Status", employment_options,
        index=employment_options.index(user_data.get("employee_status", "Employed")),
    )
    residence = st.selectbox(
        "Residence Type", residence_options,
        index=residence_options.index(user_data.get("residence_type", "Owned")),
    )
    cibil = st.slider(
        "CIBIL Score", min_value=300, max_value=900,
        value=int(user_data.get("cibil_score", 650)),
    )
    loan_amount = st.number_input(
        "Loan Amount (₹)", min_value=10000.0,
        value=float(user_data.get("loan_amount", 10000.0)),
    )
    loan_interest = st.number_input(
        "Loan Interest (%)", min_value=0.0, max_value=100.0,
        value=float(user_data.get("loan_interest", 10.0)),
    )
    loan_type = st.selectbox(
        "Loan Type", loan_types,
        index=loan_types.index(user_data.get("loan_type", "House")),
    )
    purpose = st.text_input(
        "Purpose of Loan", value=user_data.get("loan_purpose", "")
    )
    loan_term = st.number_input(
        "Loan Term (months)", min_value=6, max_value=360,
        value=int(user_data.get("loan_term", 60)),
    )
    active_loans = st.number_input(
        "Active Loans", min_value=0,
        value=int(user_data.get("active_loans", 0)),
    )
    employment_years = st.number_input(
        "Years of Employment", min_value=0, max_value=60,
        value=int(user_data.get("employment_years", 5)),
    )
    credit_history_years = st.number_input(
        "Credit History (years)", min_value=0, max_value=80,
        value=int(user_data.get("credit_history_years", 5)),
    )
    default_on_file = st.selectbox(
        "Previous Default on Credit File", ["N", "Y"],
        index=["N", "Y"].index(user_data.get("default_on_file", "N")),
    )

    annual_income = float(user_data.get("income_annum", 0))
    percent_income = loan_amount / annual_income if annual_income > 0 else 0

    if st.button("Save Loan Details"):
        if purpose.strip():
            user_data.update(
                {
                    "marital_status": marital_status,
                    "employee_status": emp_status,
                    "residence_type": residence,
                    "cibil_score": int(cibil),
                    "loan_amount": float(loan_amount),
                    "loan_interest": float(loan_interest),
                    "loan_percent_income": float(percent_income),
                    "loan_type": loan_type,
                    "loan_purpose": purpose.strip(),
                    "loan_term": int(loan_term),
                    "active_loans": int(active_loans),
                    "employment_years": int(employment_years),
                    "credit_history_years": int(credit_history_years),
                    "default_on_file": default_on_file,
                }
            )
            st.success("✅ Loan details saved.")
        else:
            st.warning("Enter the purpose of the loan.")

    col_back, col_next = st.columns(2)
    if col_back.button("⬅ Previous", key="loan_back"):
        st.session_state.current_page = 0
        st.rerun()
    if col_next.button("Next ➡", key="loan_next"):
        if not user_data.get("loan_purpose"):
            st.warning("Please save your loan details first.")
        else:
            st.session_state.current_page = 2
            st.rerun()


# Upload Documents
elif page == "Upload Documents":
    st.subheader(page)
    st.warning(
        "Only upload documents in a trusted local environment. This prototype "
        "stores extracted text in the current Streamlit session and does not "
        "verify document authenticity."
    )

    aadhaar_file = st.file_uploader(
        "Upload Aadhaar Card (Image/PDF)",
        type=["png", "jpg", "jpeg", "pdf"],
        key="aadhaar_upload",
    )
    if aadhaar_file is not None:
        try:
            aadhaar_text = extract_text_from_file(aadhaar_file)
            user_data["aadhar_text"] = aadhaar_text
            st.success("✅ Aadhaar text extracted.")
            with st.expander("View Extracted Aadhaar Text"):
                st.text(aadhaar_text)
        except Exception as exc:
            st.error(f"Could not extract Aadhaar text: {exc}")

    pan_file = st.file_uploader(
        "Upload PAN Card (Image/PDF)",
        type=["png", "jpg", "jpeg", "pdf"],
        key="pan_upload",
    )
    if pan_file is not None:
        try:
            pan_text = extract_text_from_file(pan_file)
            user_data["pan_text"] = pan_text
            st.success("✅ PAN text extracted.")
            with st.expander("View Extracted PAN Text"):
                st.text(pan_text)
        except Exception as exc:
            st.error(f"Could not extract PAN text: {exc}")

    col_back, col_next = st.columns(2)
    if col_back.button("⬅ Previous", key="documents_back"):
        st.session_state.current_page = 1
        st.rerun()
    if col_next.button("Next ➡", key="documents_next"):
        st.session_state.current_page = 3
        st.rerun()



# --------------------------------------------------
# Final Decision
# --------------------------------------------------
elif page == "Final Decision":
    st.subheader(page)
    st.write("Review the saved details before running the prototype model.")

    required_fields = ["name", "income_annum", "loan_amount", "loan_purpose"]
    missing_fields = [
        field for field in required_fields if not user_data.get(field)
    ]

    if missing_fields:
        st.warning(
            "Some required information is missing. Return to the earlier pages "
            "and save your details before submitting."
        )

    else:
        st.write(f"**Applicant:** {user_data.get('name', '')}")
        st.write(
            f"**Loan amount:** ₹{user_data.get('loan_amount', 0):,.2f}"
        )
        st.write(
            f"**CIBIL score entered:** "
            f"{user_data.get('cibil_score', 'Not provided')}"
        )

        if st.button("Submit Application", type="primary"):
            try:
                # 1. Verify Aadhaar text and applicant name
                aadhaar_text = re.sub(
                    r"\s+", "", user_data.get("aadhar_text", "")
                ).casefold()

                applicant_name = re.sub(
                    r"\s+", "", user_data.get("name", "")
                ).casefold()

                if not aadhaar_text:
                    st.error(
                        "Upload an Aadhaar document and extract its text first."
                    )
                    st.stop()

                if applicant_name not in aadhaar_text:
                    st.error(
                        "The applicant name was not found in the extracted "
                        "Aadhaar text. Check the document or OCR result."
                    )
                    st.stop()

                # 2. Build model input
                input_df = build_model_input(user_data)

                # 3. Run ML prediction
                prediction = int(model.predict(input_df)[0])

                # 4. Get class probabilities
                probabilities = model.predict_proba(input_df)[0]
                classes = list(model.classes_)

                # Dataset convention: class 1 = default, class 0 = non-default
                if 1 in classes:
                    default_probability = float(
                        probabilities[classes.index(1)]
                    )
                else:
                    default_probability = 0.0

                if 0 in classes:
                    approval_probability = float(
                        probabilities[classes.index(0)]
                    )
                else:
                    approval_probability = 1.0 - default_probability

                # 5. Send approval probability to LangGraph
                result = graph.invoke(
                    {
                        "verified": True,
                        "risk_level": "",
                        "prediction": prediction,
                        "probability": approval_probability,
                        "decision": "",
                        
                    }
                )
                st.write("DEBUG - Probability sent to LangGraph:", approval_probability)

                decision = result["decision"]
                risk_level = result["risk_level"]

                # 6. Save result in session
                user_data["default_probability"] = default_probability
                user_data["approval_probability"] = approval_probability
                user_data["prediction"] = prediction
                user_data["decision"] = decision
                user_data["risk_level"] = risk_level

                # 7. Display results
                st.metric(
                    "Estimated non-default probability",
                    f"{approval_probability * 100:.2f}%"
                )

                st.metric(
                    "Estimated default probability",
                    f"{default_probability * 100:.2f}%"
                )

                st.write(f"**Risk Level:** {risk_level}")

                st.caption(
                    "Prototype estimates based on the trained model. "
                    "These are not real lending decisions or validated "
                    "financial risk assessments."
                )

                # 8. Final decision display
                if decision == "APPROVED":
                    approval_id = "LN-" + uuid.uuid4().hex[:8].upper()
                    user_data["approval_id"] = approval_id

                    st.success("Prototype result: Approved")
                    st.markdown(f"### Reference ID: `{approval_id}`")

                    send_decision_email(
                        user_data.get("email", ""),
                        user_data.get("name", ""),
                        "approved",
                        {"reference_id": approval_id},
                    )

                elif decision == "MANUAL_REVIEW":
                    st.warning("Prototype result: Manual review required")

                    send_decision_email(
                        user_data.get("email", ""),
                        user_data.get("name", ""),
                        "manual review",
                        {
                            "approval_probability": (
                                f"{approval_probability * 100:.2f}%"
                            )
                        },
                    )

                else:
                    st.error("Prototype result: Not approved")
                    st.markdown("#### General next steps")

                    st.markdown(
                        "- Review the information entered for accuracy.\n"
                        "- Check your credit report for errors.\n"
                        "- Ask a qualified lender about its eligibility criteria."
                    )

                    send_decision_email(
                        user_data.get("email", ""),
                        user_data.get("name", ""),
                        "not approved",
                        {
                            "note": (
                                "Prototype model result; "
                                "not a real lending decision."
                            )
                        },
                    )

            except Exception as exc:
                st.error(f"Prediction error: {exc}")

    if st.button("⬅ Previous", key="final_back"):
        st.session_state.current_page = 2
        st.rerun()
