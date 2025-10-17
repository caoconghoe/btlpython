"""
Face Attendance / Timekeeping App (Python + Streamlit)
-----------------------------------------------------
Single-file Streamlit app that supports:
  • Face recognition check-in/out (single-scan per event)
  • Employee CRUD (add via camera or file upload)
  • Working-hours report (per employee per day; hours = last - first scan)
  • CSV/XLSX export

Quick start
-----------
1) Create and activate a virtual environment
   python -m venv venv
   # Windows: venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate

2) Install dependencies
   pip install streamlit opencv-python face_recognition numpy pandas pillow openpyxl

   # If face_recognition/dlib is hard to install on Windows, try:
   #   conda install -c conda-forge dlib
   #   pip install face_recognition

3) Run the app
   streamlit run app.py

4) Open the local URL shown by Streamlit (usually http://localhost:8501)

Security & privacy notes
------------------------
• Obtain consent from employees. Store only embeddings (not raw face images) when possible.
• Protect the database file, and consider encrypting embeddings at rest.
• Threshold default is conservative (0.45). Calibrate on your dataset.

"""
import io
import os
import base64
import sqlite3
import datetime as dt
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import face_recognition
except Exception as e:
    face_recognition = None
    _face_err = e

DB_PATH = "face_attendance.db"
EMBED_SIZE = 128
DEFAULT_TOL = 0.45  # lower = stricter

# ---------------------------
# Database helpers
# ---------------------------

def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    con = get_conn()
    cur = con.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS employees (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            emp_code TEXT UNIQUE,
            name TEXT NOT NULL,
            department TEXT,
            embedding BLOB NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            emp_id INTEGER NOT NULL,
            ts TEXT NOT NULL,
            device TEXT,
            FOREIGN KEY(emp_id) REFERENCES employees(id)
        );
        """
    )
    con.commit()
    con.close()


def np_to_blob(vec: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, vec.astype(np.float32))
    return buf.getvalue()


def blob_to_np(blob: bytes) -> np.ndarray:
    buf = io.BytesIO(blob)
    buf.seek(0)
    return np.load(buf)


# ---------------------------
# Face encoding / matching
# ---------------------------

@st.cache_data(show_spinner=False)
def load_all_embeddings() -> pd.DataFrame:
    con = get_conn()
    df = pd.read_sql_query(
        "SELECT id, emp_code, name, department, embedding FROM employees", con
    )
    con.close()
    # Convert embedding blob -> np.array
    if not df.empty:
        df["embedding_vec"] = df["embedding"].apply(blob_to_np)
    else:
        df["embedding_vec"] = []
    return df


def face_encode_from_image(img: Image.Image) -> Optional[np.ndarray]:
    """Return 128D face embedding from a PIL image. None if not found."""
    if face_recognition is None:
        raise RuntimeError(f"face_recognition not available: {_face_err}")
    rgb = np.array(img.convert("RGB"))
    # model="hog" fast CPU; use model="cnn" if you installed dlib CNN and have GPU
    boxes = face_recognition.face_locations(rgb, model="hog")
    if not boxes:
        return None
    encs = face_recognition.face_encodings(rgb, known_face_locations=boxes)
    if len(encs) == 0:
        return None
    return encs[0]


def match_employee(embedding: np.ndarray, tol: float = DEFAULT_TOL) -> Optional[dict]:
    df = load_all_embeddings()
    if df.empty:
        return None
    known = np.stack(df["embedding_vec"].to_list(), axis=0)
    dists = face_recognition.face_distance(known, embedding)
    idx = int(np.argmin(dists))
    if dists[idx] < tol:
        row = df.iloc[idx].to_dict()
        row["distance"] = float(dists[idx])
        return row
    return None


# ---------------------------
# Employee CRUD
# ---------------------------

def add_employee(emp_code: str, name: str, department: str, embedding: np.ndarray) -> Tuple[bool, str]:
    con = get_conn()
    cur = con.cursor()
    try:
        cur.execute(
            "INSERT INTO employees(emp_code, name, department, embedding, created_at) VALUES(?,?,?,?,?)",
            (emp_code, name, department, np_to_blob(embedding), dt.datetime.now().isoformat()),
        )
        con.commit()
        return True, "Đã thêm nhân viên."
    except sqlite3.IntegrityError:
        return False, "Mã nhân viên đã tồn tại."
    except Exception as e:
        return False, f"Lỗi: {e}"
    finally:
        con.close()


def delete_employee(emp_id: int) -> None:
    con = get_conn()
    cur = con.cursor()
    cur.execute("DELETE FROM employees WHERE id=?", (emp_id,))
    con.commit()
    con.close()


# ---------------------------
# Attendance
# ---------------------------

def mark_attendance(emp_id: int, device: str = "webcam") -> None:
    con = get_conn()
    cur = con.cursor()
    cur.execute(
        "INSERT INTO attendance(emp_id, ts, device) VALUES(?,?,?)",
        (emp_id, dt.datetime.now().isoformat(), device),
    )
    con.commit()
    con.close()


@st.cache_data(show_spinner=False)
def get_attendance(df_emp: pd.DataFrame, start: Optional[dt.date] = None, end: Optional[dt.date] = None) -> pd.DataFrame:
    con = get_conn()
    q = "SELECT emp_id, ts, device FROM attendance"
    params: List[str] = []
    if start and end:
        q += " WHERE date(ts) BETWEEN ? AND ?"
        params.extend([start.isoformat(), end.isoformat()])
    elif start:
        q += " WHERE date(ts) >= ?"
        params.append(start.isoformat())
    elif end:
        q += " WHERE date(ts) <= ?"
        params.append(end.isoformat())
    df = pd.read_sql_query(q, con, params=params)
    con.close()
    if df.empty:
        return df
    # Join employee info
    id2info = df_emp.set_index("id")["name"].to_dict()
    code2dept = df_emp.set_index("id")["department"].to_dict()
    df["name"] = df["emp_id"].map(id2info)
    df["department"] = df["emp_id"].map(code2dept)
    df["ts"] = pd.to_datetime(df["ts"])  # local naive time
    return df


def compute_work_hours(att_df: pd.DataFrame) -> pd.DataFrame:
    if att_df.empty:
        return att_df
    df = att_df.copy()
    df["date"] = df["ts"].dt.date
    agg = (
        df.sort_values(["emp_id", "ts"])  # ensure order
        .groupby(["emp_id", "name", "department", "date"])  # per day
        .agg(first_in=("ts", "min"), last_out=("ts", "max"), scans=("ts", "count"))
        .reset_index()
    )
    agg["hours"] = (agg["last_out"] - agg["first_in"]).dt.total_seconds() / 3600.0
    # If only 1 scan, treat hours as 0 (could be configured)
    agg.loc[agg["scans"] <= 1, "hours"] = 0.0
    return agg


# ---------------------------
# UI Helpers
# ---------------------------

def bytes_from_uploaded(file) -> bytes:
    return file.getvalue()


def image_from_file_uploader(file) -> Image.Image:
    return Image.open(io.BytesIO(bytes_from_uploaded(file)))


def make_download_button(df: pd.DataFrame, filename: str, label: str):
    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(label=label + " (CSV)", data=csv, file_name=filename + ".csv", mime="text/csv")
    # XLSX
    xbuf = io.BytesIO()
    with pd.ExcelWriter(xbuf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Report")
    st.download_button(label=label + " (XLSX)", data=xbuf.getvalue(), file_name=filename + ".xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ---------------------------
# Streamlit App
# ---------------------------

def page_employees():
    st.subheader("Quản lý nhân viên")

    # List employees
    df_emp = load_all_embeddings()
    if df_emp.empty:
        st.info("Chưa có nhân viên nào.")
    else:
        st.dataframe(df_emp[["id", "emp_code", "name", "department"]])

    st.divider()
    st.markdown("### Thêm nhân viên mới")
    with st.form("emp_add"):
        col1, col2 = st.columns(2)
        with col1:
            emp_code = st.text_input("Mã nhân viên", placeholder="VD: E001")
            name = st.text_input("Họ tên")
            dept = st.text_input("Phòng ban", placeholder="VD: Sales")
        with col2:
            mode = st.radio("Nguồn ảnh khuôn mặt", ["Chụp camera", "Tải ảnh"], horizontal=True)
            cap_img = None
            upl_img = None
            if mode == "Chụp camera":
                cap_img = st.camera_input("Chụp khuôn mặt rõ, đủ sáng")
            else:
                upl_img = st.file_uploader("Tải ảnh (jpg/png)", type=["jpg", "jpeg", "png"]) 
        submitted = st.form_submit_button("Lưu nhân viên")

    if submitted:
        if not emp_code or not name:
            st.warning("Nhập đủ Mã NV và Họ tên.")
        else:
            img: Optional[Image.Image] = None
            if mode == "Chụp camera" and cap_img is not None:
                img = image_from_file_uploader(cap_img)
            elif mode == "Tải ảnh" and upl_img is not None:
                img = image_from_file_uploader(upl_img)
            if img is None:
                st.error("Chưa có ảnh khuôn mặt.")
            else:
                enc = face_encode_from_image(img)
                if enc is None:
                    st.error("Không phát hiện được khuôn mặt rõ ràng trong ảnh. Thử lại.")
                else:
                    ok, msg = add_employee(emp_code.strip(), name.strip(), dept.strip(), enc)
                    st.success(msg) if ok else st.error(msg)
                    load_all_embeddings.clear()  # refresh cache

    st.divider()
    st.markdown("### Xoá nhân viên")
    if not load_all_embeddings().empty:
        sel = st.selectbox(
            "Chọn nhân viên để xoá",
            options=[(int(r.id), f"[{r.emp_code}] {r.name}") for r in load_all_embeddings()[["id", "emp_code", "name"]].itertuples()],
            format_func=lambda x: x[1] if isinstance(x, tuple) else x,
        )
        if st.button("Xoá") and isinstance(sel, tuple):
            delete_employee(sel[0])
            st.success("Đã xoá.")
            load_all_embeddings.clear()


def page_attendance():
    st.subheader("Chấm công bằng khuôn mặt")
    st.write("Chụp ảnh khuôn mặt để chấm công. Ảnh không lưu, chỉ lưu embedding và thời điểm.")

    tol = st.slider("Ngưỡng nhận diện (nhỏ = chặt)", min_value=0.30, max_value=0.70, value=DEFAULT_TOL, step=0.01)
    img_cap = st.camera_input("Chụp khuôn mặt")

    if img_cap is not None:
        try:
            img = image_from_file_uploader(img_cap)
            enc = face_encode_from_image(img)
            if enc is None:
                st.error("Không phát hiện được khuôn mặt. Hãy đứng gần hơn, đủ sáng và nhìn thẳng.")
            else:
                m = match_employee(enc, tol)
                if m is None:
                    st.error("Không khớp với nhân viên nào (Unknown).")
                    with st.expander("Thêm nhanh nhân viên này?"):
                        with st.form("quick_add"):
                            emp_code = st.text_input("Mã nhân viên")
                            name = st.text_input("Họ tên")
                            dept = st.text_input("Phòng ban")
                            save_now = st.form_submit_button("Thêm nhân viên từ ảnh này")
                        if save_now:
                            ok, msg = add_employee(emp_code.strip(), name.strip(), dept.strip(), enc)
                            st.success(msg) if ok else st.error(msg)
                            load_all_embeddings.clear()
                else:
                    mark_attendance(int(m["id"]))
                    st.success(f"✅ Đã chấm công cho {m['name']} (khoảng cách={m['distance']:.3f}).")
        except Exception as e:
            st.error(f"Lỗi xử lý ảnh: {e}")

    st.divider()
    st.markdown("### Lịch sử chấm công gần đây")
    df_emp = load_all_embeddings()
    att = get_attendance(df_emp)
    if att.empty:
        st.info("Chưa có dữ liệu.")
    else:
        st.dataframe(att.sort_values("ts", ascending=False).head(50))


def page_reports():
    st.subheader("Báo cáo giờ làm việc")
    today = dt.date.today()
    col1, col2 = st.columns(2)
    with col1:
        start = st.date_input("Từ ngày", value=today.replace(day=1))
    with col2:
        end = st.date_input("Đến ngày", value=today)

    df_emp = load_all_embeddings()
    att = get_attendance(df_emp, start=start, end=end)
    if att.empty:
        st.info("Không có dữ liệu trong khoảng ngày đã chọn.")
        return

    daily = compute_work_hours(att)

    st.markdown("#### Công theo ngày (mỗi người mỗi ngày)")
    st.dataframe(daily)

    st.markdown("#### Tổng hợp theo nhân viên")
    total = (
        daily.groupby(["emp_id", "name", "department"]).agg(
            days=("date", "nunique"),
            total_hours=("hours", "sum"),
            scans=("scans", "sum"),
        ).reset_index()
    )
    total["total_hours"] = total["total_hours"].round(2)
    st.dataframe(total)

    st.markdown("#### Xuất báo cáo")
    make_download_button(daily, filename=f"daily_hours_{start}_{end}", label="Tải bảng công ngày")
    make_download_button(total, filename=f"summary_hours_{start}_{end}", label="Tải tổng hợp nhân viên")


# ---------------------------
# Main
# ---------------------------

def main():
    st.set_page_config(page_title="Face Attendance", page_icon="🕒", layout="wide")

    if face_recognition is None:
        st.error(
            "Không tải được thư viện face_recognition. Xem log cài đặt và thử lại.\n\n"
            f"Chi tiết: {_face_err}"
        )
        st.stop()

    init_db()

    st.sidebar.title("🕒 Chấm công khuôn mặt")
    page = st.sidebar.radio("Điều hướng", ["Chấm công", "Nhân viên", "Báo cáo"], index=0)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Tip: Hãy chụp trong môi trường đủ sáng, khuôn mặt chiếm ~60% khung hình, không đeo khẩu trang." 
    )

    if page == "Chấm công":
        page_attendance()
    elif page == "Nhân viên":
        page_employees()
    else:
        page_reports()


if __name__ == "__main__":
    main()
