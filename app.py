import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from scipy.stats import chi2_contingency
import statsmodels.api as sm
from PIL import Image
import easyocr, re, io

st.set_page_config(page_title="AJAEB CL-AI", page_icon="🔬", layout="wide")

@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'], gpu=False)

def parse_image(img_file):
    txt = " ".join(load_ocr().readtext(np.array(Image.open(img_file)), detail=0))
    res = {"raw": txt, "sp": 1 if re.search(r'(pyogenes|streptococcus|positive|\+ve)', txt, re.I) else 0}
    if m := re.search(r'(\d+(?:\.\d+)?)\s*(?:x\s*10\^?(\d+)|cfu)', txt, re.I):
        res["cfu"] = max(10, min(int(float(m.group(1)) * (10 ** int(m.group(2) or 0))), 1000000000))
    if m := re.search(r'(?:age|yr|years)[:\s]*(\d{1,3})', txt, re.I):
        res["age"] = max(1, min(int(m.group(1)), 110))
    if m := re.search(r'(\d+(?:\.\d+)?)\s*mm', txt, re.I):
        res["size"] = max(1.0, min(float(m.group(1)), 150.0))
    if m := re.search(r'\+([1-4])', txt):
        res["para"] = int(m.group(1))
    return res

def sample_data():
    np.random.seed(42)
    n = 250
    sp = np.random.randint(0, 2, n)
    cfu = np.round(10 ** np.random.uniform(2.5, 7.0, n), 0)
    res = np.random.randint(0, 8, n)
    para = np.random.randint(1, 5, n)
    age = np.random.randint(5, 75, n)
    gen = np.random.randint(0, 2, n)
    dur = np.random.randint(1, 24, n)
    size = np.round(np.random.uniform(5.0, 50.0, n), 1)
    site = np.random.randint(1, 4, n)
    r_score = (sp * 2.5) + (np.log10(cfu) * 0.4) + (res * 0.5) + (para * 0.4) + (dur * 0.1)
    return pd.DataFrame({
        'S_pyogenes': sp, 'Total_CFU': cfu, 'Resistance_Score': res, 'Parasite_Load': para,
        'Age': age, 'Gender': gen, 'Lesion_Duration': dur, 'Lesion_Size': size,
        'Anatomical_Site': site, 'Healing_Rate': ((r_score + size * 0.05) > 7.5).astype(int),
        'Complication_Risk': (r_score > 6.5).astype(int)
    })

def train_models(df):
    d = df.copy()
    d['Log_CFU'] = np.log10(d['Total_CFU'].replace(0, 1))
    cols = ['S_pyogenes', 'Log_CFU', 'Resistance_Score', 'Parasite_Load', 'Age', 'Gender', 'Lesion_Duration', 'Lesion_Size', 'Anatomical_Site']
    X, yh, yr = d[cols], d['Healing_Rate'], d['Complication_Risk']
    X_tr, X_te, yh_tr, yh_te, yr_tr, yr_te = train_test_split(X, yh, yr, test_size=0.2, random_state=42)
    sc = StandardScaler()
    X_all_s = sc.fit_transform(X)
    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
    mh = MLPClassifier(hidden_layer_sizes=(16, 8), alpha=0.01, max_iter=1500, random_state=42)
    mr = MLPClassifier(hidden_layer_sizes=(16, 8), alpha=0.01, max_iter=1500, random_state=42)
    cv_h = cross_val_score(mh, X_all_s, yh, cv=5).mean() * 100
    cv_r = cross_val_score(mr, X_all_s, yr, cv=5).mean() * 100
    mh.fit(X_tr_s, yh_tr)
    mr.fit(X_tr_s, yr_tr)
    return sc, mh, mr, accuracy_score(yh_te, mh.predict(X_te_s)) * 100, accuracy_score(yr_te, mr.predict(X_te_s)) * 100, cv_h, cv_r

with st.sidebar:
    st.header("📂 إدارة بيانات البحث (Excel)")
    up_file = st.file_uploader("ارفعي ملف Excel (.xlsx) لتدريب النموذج", type=["xlsx"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as w:
        sample_data().head(5).to_excel(w, index=False, sheet_name='Patients_Data')
    st.download_button("📥 تحميل قالب Excel جاهز للتعبئة", buf.getvalue(), "CL_Research_Template.xlsx")
    st.info("**دليل الرموز:**\n- `S_pyogenes`: 1 موجود / 0 غير موجود\n- `Gender`: 1 ذكر / 0 أنثى\n- `Anatomical_Site`: 1 وجه / 2 أطراف / 3 جذع\n- `Healing_Rate`: 0 سريع / 1 بطيء\n- `Complication_Risk`: 0 منخفض / 1 مرتفع")

try:
    df_src = pd.read_excel(up_file) if up_file else sample_data()
    status = f"✅ بيانات حقيقية ({len(df_src)} حالة)" if up_file else "ℹ️ بيانات تجريبية (250 حالة)"
except Exception as e:
    st.error(f"خطأ في الملف: {e}")
    df_src, status = sample_data(), "⚠️ بيانات تجريبية"

sc, mh, mr, acc_h, acc_r, cv_h, cv_r = train_models(df_src)
st.title("🔬 AJAEB CL-AI: Cutaneous Leishmaniasis Clinical Decision Support")
st.markdown("**Developed by: FATMA FATHI AJAEB | Ph.D. Research Project — Al-Khums, Libya**")

c1, c2, c3, c4 = st.columns(4)
c1.info(status)
c2.metric("دقة الالتئام (Test / 5-Fold CV)", f"{acc_h:.1f}% / {cv_h:.1f}%")
c3.metric("دقة المضاعفات (Test / 5-Fold CV)", f"{acc_r:.1f}% / {cv_r:.1f}%")
c4.metric("حجم العينة (Sample Size)", f"{len(df_src)} مريض")

t1, t2 = st.tabs(["🩺 التشخيص التنبؤي وقراءة الصور", "📊 التحليل الإحصائي المتقدم"])

with t1:
    with st.expander("📸 استخراج البيانات تلقائياً من صورة ورقة المختبر (OCR)"):
        img_in = st.file_uploader("ارفعي صورة واضحة لورقة التحاليل (بالإنجليزية)", type=["png", "jpg", "jpeg"])
        if img_in:
            st.image(img_in, width=250)
            if st.button("🪄 قراءة الأرقام من الصورة"):
                with st.spinner("جاري استخراج البيانات..."):
                    st.session_state["ocr"] = parse_image(img_in)
                    st.success("تمت القراءة! راجعي القيم أدناه.")
                    st.text(st.session_state["ocr"].get("raw", ""))

    ocr = st.session_state.get("ocr", {})
    cl, cc = st.columns(2)
    with cl:
        st.subheader("🧫 1. النتائج الميكروبيولوجية")
        pid = st.text_input("رقم المريض (Patient ID)", "PT-001")
        sp_in = st.selectbox("بكتيريا S. pyogenes", ["غير موجودة (Negative)", "موجودة (Positive)"], index=ocr.get("sp", 0))
        cfu_in = st.number_input("العد البكتيري الكلي (CFU/mL)", 10, 1000000000, ocr.get("cfu", 50000), step=5000)
        res_in = st.slider("عدد المضادات المقاومة (Resistance Score)", 0, 12, 3)
        para_in = st.selectbox("كثافة الطفيلي (Giemsa)", [1, 2, 3, 4], index=ocr.get("para", 1) - 1, format_func=lambda x: f"+{x}")
    with cc:
        st.subheader("🩺 2. البيانات السريرية")
        age_in = st.number_input("عمر المريض (سنة)", 1, 110, ocr.get("age", 28))
        gen_in = st.radio("الجنس", ["ذكر (Male)", "أنثى (Female)"], horizontal=True)
        dur_in = st.number_input("مدة القرحة (بالأسابيع)", 1, 100, 5)
        size_in = st.number_input("قطر القرحة (mm)", 1.0, 150.0, ocr.get("size", 18.5))
        site_in = st.selectbox("مكان الإصابة", ["الوجه والرقبة", "الأطراف (اليدين/الرجلين)", "الجذع"])

    if st.button("🔍 إجراء التحليل التنبؤي وإصدار التقرير", type="primary", use_container_width=True):
        s_map = {"الوجه والرقبة": 1, "الأطراف (اليدين/الرجلين)": 2, "الجذع": 3}
        x_in = sc.transform(pd.DataFrame([{'S_pyogenes': 1 if "موجودة" in sp_in else 0, 'Log_CFU': np.log10(max(cfu_in, 1)), 'Resistance_Score': res_in, 'Parasite_Load': para_in, 'Age': age_in, 'Gender': 1 if "ذكر" in gen_in else 0, 'Lesion_Duration': dur_in, 'Lesion_Size': size_in, 'Anatomical_Site': s_map[site_in]}]))
        hp, hprob = mh.predict(x_in)[0], mh.predict_proba(x_in)[0][1] * 100
        rp, rprob = mr.predict(x_in)[0], mr.predict_proba(x_in)[0][1] * 100

        st.subheader(f"📋 التقرير التنبؤي للحالة: {pid}")
        rc1, rc2 = st.columns(2)
        if rp == 1:
            r_txt, rec = f"High Risk ({rprob:.1f}%)", "Immediate antibiotic intervention based on AST."
            rc1.error(f"⚠️ **خطر المضاعفات الثانوية: مرتفع ({rprob:.1f}%)**\n\nيُوصى بالتدخل الفوري بالمضادات الحيوية بناءً على اختبار الحساسية.")
        else:
            r_txt, rec = f"Low Risk ({rprob:.1f}%)", "Standard antileishmanial care; no urgent antibiotics."
            rc1.success(f"✅ **خطر المضاعفات الثانوية: منخفض ({rprob:.1f}%)**\n\nلا حاجة لمضادات جهازية عاجلة، يُكتفى بالعلاج القياسي.")

        if hp == 1:
            h_txt, note = f"Prolonged / Chronic ({hprob:.1f}%)", "High risk of delayed healing or scarring."
            rc2.warning(f"⏳ **معدل الالتئام المتوقع: بطيء ({hprob:.1f}%)**\n\nاحتمالية مرتفعة لتأخر الشفاء أو التندب؛ يتطلب متابعة دقيقة.")
        else:
            h_txt, note = f"Fast Healing ({100 - hprob:.1f}%)", "Good expected response within standard timeframe."
            rc2.info(f"⚡ **معدل الالتئام المتوقع: سريع ({100 - hprob:.1f}%)**\n\nاستجابة متوقعة جيدة للعلاج القياسي.")

        rep = f"AJAEB CL-AI CLINICAL DECISION SUPPORT SYSTEM\nDeveloped by: FATMA FATHI AJAEB (Ph.D. Researcher - Al-Khums, Libya)\n============================================================\nID: {pid} | Age: {age_in} | Gender: {gen_in}\nLesion: {size_in}mm, {dur_in}wks, {site_in}\nLab: S.pyogenes={sp_in}, CFU={cfu_in:,}, Resistance={res_in}, Parasite=+{para_in}\nRisk: {r_txt} -> {rec}\nHealing: {h_txt} -> {note}"
        st.download_button("🖨️ تحميل تقرير المريض للطباعة", rep, f"Report_{pid}.txt")

with t2:
    st.subheader("📊 التحليل الإحصائي المتقدم واختبار الفرضيات")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**1. بكتيريا S. pyogenes ومعدل الالتئام (Chi-Square Test)**")
        d1 = df_src.groupby(['S_pyogenes', 'Healing_Rate']).size().unstack(fill_value=0)
        chi2, p_val, _, _ = chi2_contingency(d1)
        d1.index, d1.columns = ['سالب (-)', 'موجب (+)'], ['التئام سريع', 'التئام بطيء']
        st.bar_chart(d1)
        sig_msg = "دال إحصائياً (Significant)" if p_val < 0.05 else "غير دال إحصائياً"
        st.info(f"**Chi-Square ($\chi^2$):** {chi2:.2f} | **$p$-value:** {p_val:.4f} ({sig_msg})")
    with g2:
        st.markdown("**2. الانحدار اللوجستي لخطر المضاعفات (Odds Ratios)**")
        try:
            d_log = df_src.copy()
            d_log['Log_CFU'] = np.log10(d_log['Total_CFU'].replace(0, 1))
            X_log = sm.add_constant(d_log[['S_pyogenes', 'Log_CFU', 'Resistance_Score', 'Parasite_Load', 'Lesion_Size']])
            logit_mod = sm.Logit(d_log['Complication_Risk'], X_log).fit(disp=False)
            res_df = pd.DataFrame({'Odds Ratio (OR)': np.exp(logit_mod.params).round(2), 'P-value': logit_mod.pvalues.round(4)}).drop('const')
            st.dataframe(res_df, use_container_width=True)
        except Exception:
            st.warning("يتطلب الانحدار اللوجستي تنوعاً كافياً في البيانات المرفوعة لحساب نسب الأرجحية.")
    g3, g4 = st.columns(2)
    with g3:
        st.markdown("**3. كثافة الطفيلي مقابل خطر المضاعفات**")
        d3 = df_src.groupby(['Parasite_Load', 'Complication_Risk']).size().unstack(fill_value=0)
        d3.index, d3.columns = [f"+{i}" for i in d3.index], ['خطر منخفض', 'خطر مرتفع']
        st.bar_chart(d3)
    with g4:
        st.markdown("**4. مصفوفة الارتباط بين المتغيرات (Correlation Matrix)**")
        corr_cols = ['S_pyogenes', 'Total_CFU', 'Resistance_Score', 'Parasite_Load', 'Lesion_Size', 'Healing_Rate', 'Complication_Risk']
        st.dataframe(df_src[corr_cols].corr().round(2), use_container_width=True)
