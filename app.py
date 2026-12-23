import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from PIL import Image
import easyocr
import re
import io

st.set_page_config(page_title="CL-AI Clinical Decision Support", page_icon="🔬", layout="wide")

@st.cache_resource
def load_ocr_reader():
    return easyocr.Reader(['en'], gpu=False)

def extract_lab_values_from_image(image_file):
    reader = load_ocr_reader()
    img = Image.open(image_file)
    results = reader.readtext(np.array(img), detail=0)
    full_text = " ".join(results)
    extracted = {"raw_text": full_text}
    
    extracted["s_pyogenes"] = 1 if re.search(r'(pyogenes|streptococcus|positive|\+ve)', full_text, re.IGNORECASE) else 0

    cfu_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:x\s*10\^?(\d+)|cfu)', full_text, re.IGNORECASE)
    if cfu_match:
        base = float(cfu_match.group(1))
        exp = int(cfu_match.group(2)) if cfu_match.group(2) else 0
        val = int(base * (10 ** exp)) if exp > 0 else int(base)
        extracted["cfu"] = max(10, min(val, 1000000000))

    age_match = re.search(r'(?:age|yr|years)[:\s]*(\d{1,3})', full_text, re.IGNORECASE)
    if age_match:
        extracted["age"] = max(1, min(int(age_match.group(1)), 110))

    size_match = re.search(r'(\d+(?:\.\d+)?)\s*mm', full_text, re.IGNORECASE)
    if size_match:
        extracted["size"] = max(1.0, min(float(size_match.group(1)), 150.0))

    para_match = re.search(r'\+([1-4])', full_text)
    if para_match:
        extracted["parasite"] = int(para_match.group(1))

    return extracted

def get_sample_data():
    np.random.seed(42)
    n_samples = 250
    s_pyogenes = np.random.randint(0, 2, n_samples)
    total_cfu = np.round(10 ** np.random.uniform(2.5, 7.0, n_samples), 0)
    resistance = np.random.randint(0, 8, n_samples)
    parasite = np.random.randint(1, 5, n_samples)
    age = np.random.randint(5, 75, n_samples)
    gender = np.random.randint(0, 2, n_samples)
    duration = np.random.randint(1, 24, n_samples)
    size = np.round(np.random.uniform(5.0, 50.0, n_samples), 1)
    site = np.random.randint(1, 4, n_samples)

    log_cfu = np.log10(total_cfu)
    risk_score = (s_pyogenes * 2.5) + (log_cfu * 0.4) + (resistance * 0.5) + (parasite * 0.4) + (duration * 0.1)
    y_risk = (risk_score > 6.5).astype(int)
    heal_score = risk_score + (size * 0.05)
    y_healing = (heal_score > 7.5).astype(int)

    return pd.DataFrame({
        'S_pyogenes': s_pyogenes, 'Total_CFU': total_cfu, 'Resistance_Score': resistance,
        'Parasite_Load': parasite, 'Age': age, 'Gender': gender,
        'Lesion_Duration': duration, 'Lesion_Size': size, 'Anatomical_Site': site,
        'Healing_Rate': y_healing, 'Complication_Risk': y_risk
    })

def train_ann_models(df):
    data = df.copy()
    data['Log_CFU'] = np.log10(data['Total_CFU'].replace(0, 1))
    features = ['S_pyogenes', 'Log_CFU', 'Resistance_Score', 'Parasite_Load', 
                'Age', 'Gender', 'Lesion_Duration', 'Lesion_Size', 'Anatomical_Site']
    X = data[features]
    y_heal = data['Healing_Rate']
    y_risk = data['Complication_Risk']

    X_train, X_test, y_h_train, y_h_test, y_r_train, y_r_test = train_test_split(
        X, y_heal, y_risk, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    mlp_heal = MLPClassifier(hidden_layer_sizes=(16, 8), activation='relu', alpha=0.01, max_iter=1500, random_state=42)
    mlp_heal.fit(X_train_scaled, y_h_train)

    mlp_risk = MLPClassifier(hidden_layer_sizes=(16, 8), activation='relu', alpha=0.01, max_iter=1500, random_state=42)
    mlp_risk.fit(X_train_scaled, y_r_train)

    acc_heal = accuracy_score(y_h_test, mlp_heal.predict(X_test_scaled)) * 100
    acc_risk = accuracy_score(y_r_test, mlp_risk.predict(X_test_scaled)) * 100
    return scaler, mlp_heal, mlp_risk, acc_heal, acc_risk

with st.sidebar:
    st.header("📂 إدارة بيانات البحث (Excel)")
    uploaded_file = st.file_uploader("ارفعي ملف Excel (.xlsx) لتدريب النموذج", type=["xlsx"])
    
    template_df = get_sample_data().head(5)
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
        template_df.to_excel(writer, index=False, sheet_name='Patients_Data')
    
    st.download_button(
        label="📥 تحميل قالب Excel جاهز للتعبئة",
        data=excel_buffer.getvalue(),
        file_name="CL_Research_Template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    st.divider()
    st.info("**دليل الرموز:**\n- `S_pyogenes`: 1 موجود / 0 غير موجود\n- `Gender`: 1 ذكر / 0 أنثى\n- `Anatomical_Site`: 1 وجه / 2 أطراف / 3 جذع\n- `Healing_Rate`: 0 سريع / 1 بطيء\n- `Complication_Risk`: 0 منخفض / 1 مرتفع")

if uploaded_file is not None:
    try:
        df_source = pd.read_excel(uploaded_file)
        data_status = f"✅ تم التدريب على بياناتكِ الحقيقية ({len(df_source)} حالة)"
    except Exception as e:
        st.error(f"خطأ في قراءة الملف: {e}")
        df_source = get_sample_data()
        data_status = "⚠️ تم الرجوع للبيانات التجريبية"
else:
    df_source = get_sample_data()
    data_status = "ℹ️ يعمل حالياً بالبيانات التجريبية (250 حالة)"

scaler, mlp_heal, mlp_risk, acc_heal, acc_risk = train_ann_models(df_source)

st.title("🔬 نظام دعم القرار السريري لليشمانيا الجلدية (CL-AI)")

m1, m2, m3 = st.columns(3)
m1.info(data_status)
m2.metric("دقة التنبؤ بمعدل الالتئام", f"{acc_heal:.1f}%")
m3.metric("دقة التنبؤ بخطر المضاعفات", f"{acc_risk:.1f}%")

tab_predict, tab_charts = st.tabs(["🩺 التشخيص التنبؤي وقراءة الصور", "📊 الرسوم البيانية وإحصائيات البحث"])

with tab_predict:
    with st.expander("📸 استخراج البيانات تلقائياً من صورة ورقة المختبر (OCR)", expanded=False):
        st.write("ارفعي صورة واضحة لورقة التحاليل (مكتوبة بالإنجليزية) وسيحاول النظام تعبئة الخانات تلقائياً:")
        lab_image = st.file_uploader("اختاري صورة أو التقطيها بالكاميرا", type=["png", "jpg", "jpeg"])
        
        if lab_image is not None:
            st.image(lab_image, caption="الصورة المرفوعة", width=300)
            if st.button("🪄 قراءة الأرقام من الصورة"):
                with st.spinner("جاري تحليل الصورة واستخراج النصوص..."):
                    ocr_data = extract_lab_values_from_image(lab_image)
                    st.session_state["ocr_data"] = ocr_data
                    st.success("تمت قراءة الصورة! راجعي الخانات أدناه وعدّلي أي رقم إذا لزم الأمر.")
                    with st.expander("عرض النص الخام المستخرج من الصورة"):
                        st.text(ocr_data.get("raw_text", ""))

    ocr = st.session_state.get("ocr_data", {})
    col_lab, col_clin = st.columns(2)

    with col_lab:
        st.subheader("🧫 1. النتائج الميكروبيولوجية")
        patient_id = st.text_input("رقم/رمز المريض (Patient ID)", value="PT-001")
        s_pyogenes_in = st.selectbox("بكتيريا Streptococcus pyogenes", ["غير موجودة (Negative)", "موجودة (Positive)"], index=ocr.get("s_pyogenes", 0))
        cfu_in = st.number_input("إجمالي العد البكتيري (CFU/mL)", min_value=10, max_value=1000000000, value=ocr.get("cfu", 50000), step=5000)
        res_in = st.slider("عدد المضادات المقاومة (Resistance Score)", 0, 12, 3)
        para_in = st.selectbox("كثافة الطفيلي تحت المجهر (Giemsa)", [1, 2, 3, 4], index=ocr.get("parasite", 1) - 1, format_func=lambda x: f"+{x}")

    with col_clin:
        st.subheader("🩺 2. البيانات السريرية")
        age_in = st.number_input("عمر المريض (سنة)", min_value=1, max_value=110, value=ocr.get("age", 28))
        gender_in = st.radio("الجنس", ["ذكر (Male)", "أنثى (Female)"], horizontal=True)
        dur_in = st.number_input("مدة القرحة (بالأسابيع)", min_value=1, max_value=100, value=5)
        size_in = st.number_input("قطر القرحة (mm)", min_value=1.0, max_value=150.0, value=ocr.get("size", 18.5))
        site_in = st.selectbox("مكان الإصابة (Anatomical Site)", ["الوجه والرقبة", "الأطراف (اليدين/الرجلين)", "الجذع"])

    st.divider()

    if st.button("🔍 إجراء التحليل التنبؤي وإصدار التقرير", type="primary", use_container_width=True):
        s_val = 1 if "موجودة" in s_pyogenes_in else 0
        log_cfu_val = np.log10(max(cfu_in, 1))
        gender_val = 1 if "ذكر" in gender_in else 0
        site_map = {"الوجه والرقبة": 1, "الأطراف (اليدين/الرجلين)": 2, "الجذع": 3}
        site_val = site_map[site_in]

        input_df = pd.DataFrame([{
            'S_pyogenes': s_val, 'Log_CFU': log_cfu_val, 'Resistance_Score': res_in,
            'Parasite_Load': para_in, 'Age': age_in, 'Gender': gender_val,
            'Lesion_Duration': dur_in, 'Lesion_Size': size_in, 'Anatomical_Site': site_val
        }])

        input_scaled = scaler.transform(input_df)
        heal_pred = mlp_heal.predict(input_scaled)[0]
        heal_prob = mlp_heal.predict_proba(input_scaled)[0][1] * 100
        risk_pred = mlp_risk.predict(input_scaled)[0]
        risk_prob = mlp_risk.predict_proba(input_scaled)[0][1] * 100

        st.subheader(f"📋 التقرير التنبؤي للحالة: {patient_id}")
        r_col1, r_col2 = st.columns(2)

        if risk_pred == 1:
            risk_text = f"High Risk ({risk_prob:.1f}%)"
            rec_text = "Immediate antibiotic intervention recommended based on AST."
            r_col1.error(f"⚠️ **خطر المضاعفات الثانوية: مرتفع ({risk_prob:.1f}%)**\n\nيُوصى بالتدخل الفوري بالمضادات الحيوية بناءً على نتيجة اختبار الحساسية (AST).")
        else:
            risk_text = f"Low Risk ({risk_prob:.1f}%)"
            rec_text = "No urgent systemic antibiotics needed; standard antileishmanial care."
            r_col1.success(f"✅ **خطر المضاعفات الثانوية: منخفض ({risk_prob:.1f}%)**\n\nلا حاجة لمضادات حيوية جهازية عاجلة، يُكتفى بالعلاج القياسي لليشمانيا والعناية الموضعية.")

        if heal_pred == 1:
            heal_text = f"Prolonged / Chronic ({heal_prob:.1f}%)"
