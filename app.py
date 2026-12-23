import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import io

# إعدادات الصفحة الأساسية
st.set_page_config(page_title="CL-AI Clinical Decision Support", page_icon="🔬", layout="wide")

# ==========================================
# دالة توليد بيانات تجريبية في حال عدم رفع ملف
# ==========================================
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
        'S_pyogenes': s_pyogenes,
        'Total_CFU': total_cfu,
        'Resistance_Score': resistance,
        'Parasite_Load': parasite,
        'Age': age,
        'Gender': gender,
        'Lesion_Duration': duration,
        'Lesion_Size': size,
        'Anatomical_Site': site,
        'Healing_Rate': y_healing,
        'Complication_Risk': y_risk
    })

# ==========================================
# دالة تدريب الشبكة العصبية (ANN - MLP)
# ==========================================
def train_ann_models(df):
    data = df.copy()
    # تحويل العد البكتيري إلى لوغاريتم عشري لتحسين دقة الشبكة العصبية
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

    # بناء وتدريب الشبكة العصبية (طبقتين مخفيتين 16 و 8)
    mlp_heal = MLPClassifier(hidden_layer_sizes=(16, 8), activation='relu', alpha=0.01, max_iter=1500, random_state=42)
    mlp_heal.fit(X_train_scaled, y_h_train)

    mlp_risk = MLPClassifier(hidden_layer_sizes=(16, 8), activation='relu', alpha=0.01, max_iter=1500, random_state=42)
    mlp_risk.fit(X_train_scaled, y_r_train)

    acc_heal = accuracy_score(y_h_test, mlp_heal.predict(X_test_scaled)) * 100
    acc_risk = accuracy_score(y_r_test, mlp_risk.predict(X_test_scaled)) * 100

    return scaler, mlp_heal, mlp_risk, acc_heal, acc_risk

# ==========================================
# القائمة الجانبية (Sidebar) لرفع البيانات
# ==========================================
with st.sidebar:
    st.header("📂 إدارة بيانات البحث (Excel)")
    st.markdown("ارفعي ملف Excel الخاص بمرضاكِ لتدريب الشبكة العصبية عليه مباشرة، أو استخدمي البيانات الافتراضية للتجربة.")
    
    uploaded_file = st.file_uploader("اختر ملف Excel (.xlsx)", type=["xlsx"])
    
    # زر لتحميل قالب Excel فارغ بالأسماء الصحيحة للأعمدة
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
    st.info("**دليل الرموز في ملف Excel:**\n- `S_pyogenes`: 1 موجود / 0 غير موجود\n- `Gender`: 1 ذكر / 0 أنثى\n- `Anatomical_Site`: 1 وجه / 2 أطراف / 3 جذع\n- `Healing_Rate`: 0 سريع / 1 بطيء\n- `Complication_Risk`: 0 منخفض / 1 مرتفع")

# تحديد مصدر البيانات (ملف مرفوع أم تجريبي)
if uploaded_file is not None:
    try:
        df_source = pd.read_excel(uploaded_file)
        data_status = f"✅ تم التدريب على بياناتكِ الحقيقية ({len(df_source)} حالة)"
    except Exception as e:
        st.error(f"حدث خطأ في قراءة الملف: {e}")
        df_source = get_sample_data()
        data_status = "⚠️ تم الرجوع للبيانات التجريبية بسبب خطأ في الملف"
else:
    df_source = get_sample_data()
    data_status = "ℹ️ يعمل حالياً بالبيانات التجريبية المحاكية (250 حالة)"

# تدريب النموذج
scaler, mlp_heal, mlp_risk, acc_heal, acc_risk = train_ann_models(df_source)

# ==========================================
# الواجهة الرئيسية للتطبيق
# ==========================================
st.title("🔬 نظام دعم القرار السريري لليشمانيا الجلدية (CL-AI)")
st.caption("أداة ذكاء اصطناعي مبنية على الشبكات العصبية الاصطناعية (MLP) للتنبؤ بمعدل الالتئام والمضاعفات البكتيرية")

# شريط حالة النموذج ودقته
m1, m2, m3 = st.columns(3)
m1.info(data_status)
m2.metric("دقة التنبؤ بمعدل الالتئام", f"{acc_heal:.1f}%")
m3.metric("دقة التنبؤ بخطر المضاعفات", f"{acc_risk:.1f}%")

st.divider()

# تقسيم الشاشة لإدخال بيانات المريض الجديد
col_lab, col_clin = st.columns(2)

with col_lab:
    st.subheader("🧫 1. النتائج الميكروبيولوجية")
    patient_id = st.text_input("رقم/رمز المريض (Patient ID)", value="PT-001")
    s_pyogenes_in = st.selectbox("بكتيريا Streptococcus pyogenes", ["غير موجودة (Negative)", "موجودة (Positive)"])
    cfu_in = st.number_input("إجمالي العد البكتيري (CFU/mL)", min_value=10, max_value=1000000000, value=50000, step=5000)
    res_in = st.slider("عدد المضادات المقاومة (Resistance Score)", 0, 12, 3)
    para_in = st.selectbox("كثافة الطفيلي تحت المجهر (Giemsa)", [1, 2, 3, 4], format_func=lambda x: f"+{x}")

with col_clin:
    st.subheader("🩺 2. البيانات السريرية")
    age_in = st.number_input("عمر المريض (سنة)", min_value=1, max_value=110, value=28)
    gender_in = st.radio("الجنس", ["ذكر (Male)", "أنثى (Female)"], horizontal=True)
    dur_in = st.number_input("مدة القرحة (بالأسابيع)", min_value=1, max_value=100, value=5)
    size_in = st.number_input("قطر القرحة (mm)", min_value=1.0, max_value=150.0, value=18.5)
    site_in = st.selectbox("مكان الإصابة (Anatomical Site)", ["الوجه والرقبة", "الأطراف (اليدين/الرجلين)", "الجذع"])

st.divider()

# ==========================================
# التحليل التنبؤي وتوليد التقرير
# ==========================================
if st.button("🔍 إجراء التحليل التنبؤي وإصدار التقرير", type="primary", use_container_width=True):
    s_val = 1 if "موجودة" in s_pyogenes_in else 0
    log_cfu_val = np.log10(max(cfu_in, 1))
    gender_val = 1 if "ذكر" in gender_in else 0
    site_map = {"الوجه والرقبة": 1, "الأطراف (اليدين/الرجلين)": 2, "الجذع": 3}
    site_val = site_map[site_in]

    input_df = pd.DataFrame([{
        'S_pyogenes': s_val,
        'Log_CFU': log_cfu_val,
        'Resistance_Score': res_in,
        'Parasite_Load': para_in,
        'Age': age_in,
        'Gender': gender_val,
        'Lesion_Duration': dur_in,
        'Lesion_Size': size_in,
        'Anatomical_Site': site_val
    }])

    input_scaled = scaler.transform(input_df)

    heal_pred = mlp_heal.predict(input_scaled)[0]
    heal_prob = mlp_heal.predict_proba(input_scaled)[0][1] * 100

    risk_pred = mlp_risk.predict(input_scaled)[0]
    risk_prob = mlp_risk.predict_proba(input_scaled)[0][1] * 100

    st.subheader(f"📋 التقرير التنبؤي للحالة: {patient_id}")
    r_col1, r_col2 = st.columns(2)

    if risk_pred == 1:
        risk_text = f"مرتفع (High Risk - {risk_prob:.1f}%)"
        rec_text = "يُوصى بالتدخل الفوري بالمضادات الحيوية الجهازية/الموضعية بناءً على نتيجة اختبار الحساسية (AST)."
        r_col1.error(f"⚠️ **خطر المضاعفات الثانوية:** {risk_text}\n\n{rec_text}")
    else:
        risk_text = f"منخفض (Low Risk - {risk_prob:.1f}%)"
        rec_text = "لا حاجة لتدخل عاجل بالمضادات الحيوية؛ يُكتفى بالعلاج القياسي لليشمانيا والعناية الموضعية بالجرح."
        r_col1.success(f"✅ **خطر المضاعفات الثانوية:** {risk_text}\n\n{rec_text}")

    if heal_pred == 1:
        heal_text = f"بطيء / مزمن (Prolonged - {heal_prob:.1f}%)"
        heal_note = "احتمالية مرتفعة لتأخر الالتئام أو حدوث تندب دائم؛ يتطلب جدول متابعة سريرية مكثف."
        r_col2.warning(f"⏳ **معدل الالتئام المتوقع:** {heal_text}\n\n{heal_note}")
    else:
        heal_text = f"سريع (Fast Healing - {100 - heal_prob:.1f}%)"
        heal_note = "استجابة متوقعة جيدة ضمن الإطار الزمني الطبيعي للعلاج."
        r_col2.info(f"⚡ **معدل الالتئام المتوقع:** {heal_text}\n\n{heal_note}")

    # تجهيز تقرير نصي قابل للطباعة والتحميل
    report_content = f"""============================================================
    CLINICAL DECISION SUPPORT REPORT - CUTANEOUS LEISHMANIASIS
============================================================
Patient ID:          {patient_id}
Age / Gender:        {age_in} yrs / {gender_in}
Lesion Details:      Size: {size_in} mm | Duration: {dur_in} weeks | Site: {site_in}
------------------------------------------------------------
MICROBIOLOGY & PARASITOLOGY DATA:
- S. pyogenes:       {s_pyogenes_in}
- Total Bacterial Load: {cfu_in:,} CFU/mL
- Resistance Score:  {res_in} resistant antibiotics
- Parasite Load:     +{para_in} (Giemsa smear)
------------------------------------------------------------
ARTIFICIAL NEURAL NETWORK (ANN) PREDICTIONS:
1. Secondary Complication Risk: {risk_text}
   Clinical Action: {rec_text}

2. Expected Healing Rate:       {heal_text}
   Prognosis Note:  {heal_note}
============================================================
