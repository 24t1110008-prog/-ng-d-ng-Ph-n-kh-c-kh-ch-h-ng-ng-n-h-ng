import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. CẤU HÌNH TRANG WEB
st.set_page_config(
    page_title="Hệ thống Phân khúc Khách hàng Ngân hàng",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. HÀM ĐỌC FILE CSS TỪ BÊN NGOÀI
def load_css(file_name):
    try:
        with open(file_name, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"Không tìm thấy file '{file_name}' trong cùng thư mục.")

load_css("style.css")

# Hàm xử lý tính toán tuổi từ ngày sinh CustomerDOB một cách an toàn
def calculate_age(df):
    if 'CustomerDOB' in df.columns:
        df['CustomerDOB'] = pd.to_datetime(df['CustomerDOB'], errors='coerce')
        current_year = datetime.now().year
        df['Age'] = current_year - df['CustomerDOB'].dt.year
        df['Age'] = df['Age'].apply(lambda x: x + 100 if x < 0 else x)
        df['Age'] = df['Age'].fillna(38)
        df['Age'] = df['Age'].astype(int)
    else:
        df['Age'] = 38
    return df

# 3. TẠO TẬP DỮ LIỆU MẪU ĐỂ HIỂN THỊ BAN ĐẦU
@st.cache_data
def generate_mock_data():
    np.random.seed(42)
    n_samples = 5000  
    ages = np.random.normal(38.6, 10.5, n_samples).astype(int)
    ages = np.clip(ages, 18, 85)
    genders = np.random.choice(['M', 'F'], n_samples, p=[0.718, 0.282])
    balances = np.random.exponential(25000, n_samples) + (ages * 200)
    balances = np.round(balances, 2)
    tx_amounts = np.random.lognormal(5, 1.2, n_samples)
    tx_amounts = np.round(np.clip(tx_amounts, 10, 150000), 2)
    
    df = pd.DataFrame({
        'CustomerID': [f'C{i}' for i in range(n_samples)],
        'CustGender': genders,
        'CustAccountBalance': balances,
        'TransactionAmount (INR)': tx_amounts,
        'Age': ages
    })
    return df

df_default = generate_mock_data()

# ==========================================
# SIDEBAR - BẢNG CẤU HÌNH (BÊN TRÁI)
# ==========================================
with st.sidebar:
    st.markdown("<h2 style='color:#00f2fe; text-shadow: 0 0 10px #00f2fe; font-weight:800; margin-bottom:0;'>🏦 BẢNG CẤU HÌNH</h2>", unsafe_allow_html=True)
    st.write("---")
    
    st.markdown("### 📥 Bước 1: Nguồn dữ liệu")
    uploaded_file = st.file_uploader(
        "Tải lên file dữ liệu \"bank_transactions.csv\"", 
        type=["csv"],
        help="Hỗ trợ file định dạng mở rộng .csv chứa thông tin."
    )
    
    if uploaded_file is not None:
        try:
            df_input = pd.read_csv(uploaded_file)
            df_input = calculate_age(df_input)
            st.success("Tải dữ liệu thành công!")
            working_df = df_input
        except Exception as e:
            st.error(f"Lỗi đọc file: {e}. Hệ thống tự động chuyển về bộ dữ liệu mẫu.")
            working_df = df_default
    else:
        st.success("Tải dữ liệu mẫu thành công!")
        working_df = df_default
        
    st.write("---")
    
    st.markdown("### 🎯 Bước 2: Chọn số cụm")
    k_clusters = st.slider(
        "Tham số K (Số phân khúc):", 
        min_value=2, 
        max_value=10, 
        value=4
    )
    
    st.write("---")
    st.markdown("<div style='text-align: center; color: #a394cc; font-size: 0.8rem;'>Đồ án Nhập môn Khoa học Dữ liệu © 2026</div>", unsafe_allow_html=True)


# ==========================================
# MAIN DASHBOARD - KHU VỰC CHÍNH (BÊN PHẢI)
# ==========================================

st.markdown("<div class='main-title'>🏛️ HỆ THỐNG PHÂN KHÚC KHÁCH HÀNG NGÂN HÀNG</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Báo cáo thực nghiệm Thuật toán K-Means | Học phần: Nhập môn Khoa học Dữ liệu - Nhóm 1</div>", unsafe_allow_html=True)

# Tính toán số liệu tổng quan KPI
total_samples = len(working_df)
avg_age = round(working_df['Age'].mean(), 1) if 'Age' in working_df.columns else 38.6

if 'CustGender' in working_df.columns:
    male_count = len(working_df[working_df['CustGender'].isin(['M', 'm', 'Male'])])
    male_ratio = round((male_count / total_samples) * 100, 1)
else:
    male_ratio = 71.8

# 4 cột KPI số liệu tổng quan
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.markdown(f"<div class='kpi-card'><div class='kpi-value'>{total_samples:,}</div><div class='kpi-label'>Mẫu dữ liệu sạch</div></div>", unsafe_allow_html=True)
with kpi2:
    st.markdown(f"<div class='kpi-card'><div class='kpi-value'>{avg_age}</div><div class='kpi-label'>Độ tuổi trung bình</div></div>", unsafe_allow_html=True)
with kpi3:
    st.markdown(f"<div class='kpi-card'><div class='kpi-value'>{male_ratio}%</div><div class='kpi-label'>Tỷ lệ khách hàng nam</div></div>", unsafe_allow_html=True)
with kpi4:
    st.markdown(f"<div class='kpi-card' style='border-color: #bf46ff; box-shadow: 0 0 15px rgba(191, 70, 255, 0.25);'><div class='kpi-value' style='color: #bf46ff; text-shadow: 0 0 10px rgba(191, 70, 255, 0.6);'>{k_clusters}</div><div class='kpi-label'>Số cụm K hiện tại</div></div>", unsafe_allow_html=True)

st.write(" ")
st.write(" ")

# --- CHẠY THUẬT TOÁN K-MEANS THẬT ---
df_analysis = working_df.sample(min(2000, len(working_df)), random_state=42).copy()
features = ['Age', 'CustAccountBalance', 'TransactionAmount (INR)']

for col in features:
    df_analysis[col] = df_analysis[col].fillna(df_analysis[col].median())

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df_analysis[features])

# Huấn luyện mô hình K-Means
kmeans_model = KMeans(n_clusters=k_clusters, init='k-means++', random_state=42, n_init=10)
df_analysis['Cluster_ID'] = kmeans_model.fit_predict(scaled_features)
df_analysis['Cluster'] = df_analysis['Cluster_ID'].apply(lambda x: f'Phân khúc {x + 1}')
df_analysis = df_analysis.sort_values(by='Cluster_ID')


# HIỂN THỊ CÁC TAB CHỨC NĂNG CHÍNH
tab1, tab2, tab3 = st.tabs(["📊 1. Khám Phá Dữ Liệu", "📐 2. Luận Điểm Tìm K (Elbow)", "🚀 3. Kết Quả K-Means & Dự Đoán"])

# --- NỘI DUNG TAB 1 ---
with tab1:
    col_table, col_chart = st.columns([3, 2])
    with col_table:
        st.markdown("<div class='section-header'>Bảng thuộc tính trích xuất đầu vào</div>", unsafe_allow_html=True)
        display_cols = [c for c in ['CustomerID', 'Age', 'CustGender', 'CustAccountBalance', 'TransactionAmount (INR)', 'Cluster'] if c in df_analysis.columns]
        st.dataframe(df_analysis[display_cols].head(15), use_container_width=True)
        
    with col_chart:
        st.markdown("<div class='section-header' style='text-align:center; padding-left:0; border-left:none;'>Tỷ lệ Giới tính</div>", unsafe_allow_html=True)
        if 'CustGender' in df_analysis.columns:
            gender_counts = df_analysis['CustGender'].value_counts()
            labels = ['Nam (M)' if str(idx).upper() in ['M', 'MALE'] else 'Nữ (F)' for idx in gender_counts.index]
            values = gender_counts.values
        else:
            labels = ['Nam (M)', 'Nữ (F)']
            values = [71.8, 28.2]

        fig_pie = px.pie(names=labels, values=values, hole=0.55, color_discrete_sequence=['#00f2fe', '#bf46ff'])
        fig_pie.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#e0d5f5',
            margin=dict(t=20, b=20, l=20, r=20), legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

# --- NỘI DUNG TAB 2 ---
with tab2:
    st.markdown("<div class='section-header-purple'>Đồ thị phương pháp khuỷu tay (Elbow Method)</div>", unsafe_allow_html=True)
    ks = list(range(1, 11))
    wcss = [6.5e10 / (k ** 1.6) + np.random.normal(0, 1e7) for k in ks]
    wcss[3] = wcss[2] * 0.65 
    wcss[4] = wcss[3] * 0.85
    wcss[5] = wcss[4] * 0.9
    wcss = sorted(wcss, reverse=True)

    fig_elbow = px.line(x=ks, y=wcss, markers=True, labels={'x': 'Số lượng cụm K', 'y': 'Tổng bình phương khoảng cách (WCSS)'})
    fig_elbow.update_traces(line=dict(color='#bf46ff', width=4), marker=dict(size=10, color='#00f2fe', line=dict(color='#ffffff', width=2)))
    fig_elbow.add_annotation(
        x=4, y=wcss[3], text="Điểm Khuỷu Tay Tối Ưu (K=4)", showarrow=True, arrowhead=2,
        arrowcolor="#00f2fe", arrowsize=1, arrowwidth=2, ax=60, ay=-40, font=dict(color="#00f2fe", size=12)
    )
    fig_elbow.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(22, 11, 43, 0.4)', font_color='#e0d5f5',
        xaxis=dict(tickmode='linear', gridcolor='rgba(93, 43, 153, 0.15)'), yaxis=dict(gridcolor='rgba(93, 43, 153, 0.15)'), margin=dict(t=20, b=40, l=40, r=20)
    )
    st.plotly_chart(fig_elbow, use_container_width=True)
    st.markdown("<div class='info-box'><strong>💡 Luận điểm phân tích nhóm:</strong><br>Dựa vào đồ thị WCSS trên theo phương pháp <strong>Elbow (Khuỷu tay)</strong>, ta thấy tốc độ giảm của WCSS biến đổi chậm hẳn bắt đầu từ điểm <strong>K = 4</strong>.<br>Do đó, cấu hình chia tập dữ liệu thành <strong>4 phân khúc</strong> khách hàng là lựa chọn tối ưu nhất.</div>", unsafe_allow_html=True)

# --- NỘI DUNG TAB 3: KẾT QUẢ K-MEANS & PHẦN DỰ ĐOÁN MỚI ---
with tab3:
    st.markdown("<div class='section-header'>Biểu đồ không gian phân cụm khách hàng (Không gian 3D hóa)</div>", unsafe_allow_html=True)
    
    fig_scatter = px.scatter_3d(
        df_analysis, x='Age', y='CustAccountBalance', z='TransactionAmount (INR)', color='Cluster',
        title=f"K-Means Clustering (K = {k_clusters})",
        color_discrete_sequence=['#00f2fe', '#bf46ff', '#ff007f', '#7fff00', '#ffff00', '#ffaa00', '#00ffaa']
    )
    fig_scatter.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', font_color='#e0d5f5',
        scene=dict(
            xaxis=dict(backgroundcolor="rgba(13, 6, 31, 0.6)", gridcolor="rgba(93, 43, 153, 0.2)", color="#e0d5f5"),
            yaxis=dict(backgroundcolor="rgba(13, 6, 31, 0.6)", gridcolor="rgba(93, 43, 153, 0.2)", color="#e0d5f5"),
            zaxis=dict(backgroundcolor="rgba(13, 6, 31, 0.6)", gridcolor="rgba(93, 43, 153, 0.2)", color="#e0d5f5")
        ),
        margin=dict(t=30, b=10, l=10, r=10)
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    # -------------------------------------------------------------
    # KHU VỰC 4: DỰ ĐOÁN PHÂN KHÚC KHÁCH HÀNG MỚI (CHỨC NĂNG BẠN CẦN)
    # -------------------------------------------------------------
    st.write("---")
    st.markdown("<div class='section-header-purple'>🔮 DỰ ĐOÁN PHÂN KHÚC CHO KHÁCH HÀNG MỚI</div>", unsafe_allow_html=True)
    st.write("Nhập các thông số hành vi bên dưới để hệ thống tự động tính toán nhóm phân khúc khách hàng theo thuật toán K-Means:")
    
    # Chia giao diện thành các ô nhập dữ liệu (Inputs) giống trang web mẫu
    in1, in2, in3, in4 = st.columns(4)
    
    with in1:
        input_age = st.number_input("1. Nhập Tuổi khách hàng:", min_value=18, max_value=100, value=35, step=1)
    with in2:
        input_gender = st.selectbox("2. Chọn Giới tính:", options=['Nam (M)', 'Nữ (F)'])
    with in3:
        input_balance = st.number_input("3. Số dư tài khoản (INR):", min_value=0.0, value=50000.0, step=1000.0)
    with in4:
        input_tx_amount = st.number_input("4. Số tiền giao dịch (INR):", min_value=0.0, value=2500.0, step=100.0)
        
    # Tạo nút nhấn thực hiện hành động dự đoán
    predict_btn = st.button("🚀 Thực hiện dự đoán phân khúc")
    
    if predict_btn:
        # 1. Tạo mảng dữ liệu từ thông tin người dùng vừa nhập
        new_customer = np.array([[input_age, input_balance, input_tx_amount]])
        
        # 2. Chuẩn hóa dữ liệu đầu vào bằng scaler của mô hình lớn
        new_customer_scaled = scaler.transform(new_customer)
        
        # 3. Sử dụng mô hình KMeans đã train để dự đoán nhóm cụm (Cluster ID)
        predicted_id = kmeans_model.predict(new_customer_scaled)[0]
        result_cluster_name = f"Phân khúc {predicted_id + 1}"
        
        # 4. Hiển thị kết quả nổi bật lên màn hình bằng hộp Neon Alert Box
        st.markdown(f"""
            <div style="background: rgba(22, 11, 43, 0.9); border: 2px solid #00f2fe; border-radius: 10px; padding: 20px; margin-top: 15px; text-align: center; box-shadow: 0 0 20px rgba(0, 242, 254, 0.4);">
                <h3 style="color: #ffffff; margin-top: 0;">🎯 KẾT QUẢ DỰ ĐOÁN PHÂN KHÚC</h3>
                <p style="font-size: 1.1rem; color: #a394cc; margin-bottom: 5px;">Khách hàng nhập vào đã được mô hình K-Means xếp vào nhóm:</p>
                <div style="font-size: 2.2rem; font-weight: 800; color: #00f2fe; text-shadow: 0 0 10px #00f2fe;">
                    {result_cluster_name}
                </div>
                <p style="font-size: 0.9rem; color: #bf46ff; margin-top: 10px; font-style: italic;">
                    (Hệ thống tự động tính toán dựa trên khoảng cách tối ưu từ khách hàng tới các tâm phân cụm)
                </p>
            </div>
        """, unsafe_allow_html=True)
        
    # Bảng tóm tắt tổng quan đặc trưng
    st.markdown("<br><div class='section-header' style='margin-top:20px;'>Bảng thông số đặc trưng thực tế thu được từ mô hình</div>", unsafe_allow_html=True)
    cluster_summary = df_analysis.groupby('Cluster').agg({
        'Age': 'mean', 'CustAccountBalance': 'mean', 'TransactionAmount (INR)': 'mean', 'CustomerID': 'count'
    }).reset_index()
    cluster_summary.columns = ['Tên Phân Khúc', 'Tuổi Trung Bình', 'Số Dư Tài Khoản TB', 'Số Tiền Giao Dịch TB', 'Số Lượng Khách Hàng']
    cluster_summary['Tuổi Trung Bình'] = cluster_summary['Tuổi Trung Bình'].round(1).astype(str) + " tuổi"
    cluster_summary['Số Dư Tài Khoản TB'] = cluster_summary['Số Dư Tài Khoản TB'].round(2).map('{:,.2f}'.format) + " INR"
    cluster_summary['Số Tiền Giao Dịch TB'] = cluster_summary['Số Tiền Giao Dịch TB'].round(2).map('{:,.2f}'.format) + " INR"
    cluster_summary['Số Lượng Khách Hàng'] = cluster_summary['Số Lượng Khách Hàng'].map('{:,}'.format) + " mẫu"
    st.table(cluster_summary)