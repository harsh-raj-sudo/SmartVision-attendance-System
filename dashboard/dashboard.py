import html
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


BASE = Path(__file__).resolve().parents[1]

if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from attendance.database import init_db, mark_attendance
from face_recognition.recognizer import recognize_image


DB = BASE / "database" / "attendance.db"
UNKNOWN_DIR = BASE / "captured" / "unknown"

UNKNOWN_DIR.mkdir(parents=True, exist_ok=True)
init_db()

st.set_page_config(
    page_title="SmartVision AI",
    page_icon="📷",
    layout="wide",
)

# Session settings
if "voice_enabled" not in st.session_state:
    st.session_state.voice_enabled = True

if "voice_rate" not in st.session_state:
    st.session_state.voice_rate = 1.0

if "last_greeting" not in st.session_state:
    st.session_state.last_greeting = (
        "Upload or capture an image to begin."
    )


def load_attendance():
    """Load attendance records from SQLite."""
    if not DB.exists():
        return pd.DataFrame(
            columns=[
                "id", "name", "date", "time", "confidence"
            ]
        )

    with sqlite3.connect(DB) as con:
        return pd.read_sql_query(
            """
            SELECT id, name, date, time, confidence
            FROM attendance
            ORDER BY date DESC, time DESC, id DESC
            """,
            con,
        )


def save_unknown(face):
    """Save an unknown face snapshot."""
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = UNKNOWN_DIR / f"unknown_{timestamp}.jpg"

    success = cv2.imwrite(str(output), face)

    return output if success else None


def analyze_image(image, threshold):
    """
    Recognize every face in an image, annotate the image,
    record known people, and save unknown face crops.
    """
    results = recognize_image(image, threshold=threshold)

    preview = image.copy()
    messages = []
    seen_names = set()

    for item in results:
        x, y, w, h = item["box"]
        name = item["name"]
        score = item["confidence"]

        # Draw the face rectangle and name.
        color = (
            (0, 200, 0)
            if name != "Unknown"
            else (0, 0, 255)
        )

        cv2.rectangle(
            preview,
            (x, y),
            (x + w, y + h),
            color,
            2,
        )

        cv2.putText(
            preview,
            f"{name} | {score:.0f}",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

        if name == "Unknown":
            face_crop = image[y:y + h, x:x + w]

            if face_crop.size > 0:
                save_unknown(face_crop)

            messages.append(
                "I detected a face that is not registered."
            )

        else:
            mark_attendance(name, score)

            normalized_name = name.strip().lower()

            if normalized_name not in seen_names:
                seen_names.add(normalized_name)

                if normalized_name == "harsh raj":
                    messages.append(
                        "Hi Harsh Raj! Welcome back."
                    )
                else:
                    messages.append(
                        f"Hello {name.title()}! "
                        "I recognized you."
                    )

    if not results:
        messages.append(
            "I could not detect a clear face. "
            "Please try another image."
        )

    greeting = " ".join(messages)

    return preview, results, greeting


# Sidebar
st.sidebar.title("SmartVision AI")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Attendance Records",
        "Registered People",
        "Unknown Visitors",
        "Settings",
    ],
)

# Shared data
df = load_attendance()

if not df.empty:
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

today = pd.Timestamp.now().normalize()

if df.empty:
    today_df = df.copy()
else:
    today_df = df[df["date"] == today]

unknown_files = sorted(
    UNKNOWN_DIR.glob("unknown_*.jpg"),
    reverse=True,
)

# Dashboard
if page == "Dashboard":
    st.title("SmartVision AI Dashboard")
    st.caption(
        "YOLO person detection, face recognition, "
        "attendance, and voice assistance."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Attendance Today",
        len(today_df),
    )

    col2.metric(
        "Recognized People Today",
        (
            today_df["name"].nunique()
            if not today_df.empty
            else 0
        ),
    )

    col3.metric(
        "Unknown Snapshots",
        len(unknown_files),
    )

    col4.metric(
        "All Attendance Records",
        len(df),
    )

    st.divider()

    st.subheader("Multi-Face Recognition")

    source = st.radio(
        "Choose image source",
        ["Upload Image", "Capture Image"],
        horizontal=True,
    )

    if source == "Upload Image":
        picture = st.file_uploader(
            "Upload a group photo",
            type=["jpg", "jpeg", "png"],
        )
    else:
        picture = st.camera_input(
            "Capture an image with the camera"
        )

    threshold = st.slider(
        "LBPH distance threshold",
        min_value=30,
        max_value=100,
        value=70,
        help=(
            "Lower LBPH distance generally means a closer "
            "match. Test this threshold with your dataset."
        ),
    )

    if picture is not None:
        image_bytes = np.frombuffer(
            picture.getvalue(), dtype=np.uint8
        )

        image = cv2.imdecode(
            image_bytes, cv2.IMREAD_COLOR
        )

        if image is None:
            st.error("Could not read this image.")
        else:
            try:
                preview, results, greeting = analyze_image(
                    image, threshold
                )

                st.image(
                    cv2.cvtColor(
                        preview, cv2.COLOR_BGR2RGB
                    ),
                    caption="Recognition results",
                    use_container_width=True,
                )

                st.success(
                    f"Faces detected: {len(results)}"
                )

                if results:
                    result_rows = []

                    for item in results:
                        result_rows.append({
                            "Name": item["name"],
                            "Recognition score": round(
                                item["confidence"], 1
                            ),
                            "Face box": str(item["box"]),
                        })

                    st.dataframe(
                        pd.DataFrame(result_rows),
                        use_container_width=True,
                        hide_index=True,
                    )

                st.session_state.last_greeting = greeting

            except Exception as exc:
                st.error(
                    f"Recognition failed: {exc}"
                )

    st.subheader("Voice Assistant")

    greeting = st.session_state.last_greeting

    st.info(greeting)

    if st.session_state.voice_enabled and greeting:
        # JSON encoding safely passes the message to JavaScript.
        message_json = json.dumps(greeting)
        rate_json = json.dumps(
            float(st.session_state.voice_rate)
        )

        components.html(
            f"""
            <script>
            const message = {message_json};
            const rate = {rate_json};

            if ("speechSynthesis" in window && message) {{
                window.speechSynthesis.cancel();

                const utterance =
                    new SpeechSynthesisUtterance(message);

                utterance.lang = "en-IN";
                utterance.rate = rate;
                utterance.pitch = 1.0;

                window.speechSynthesis.speak(utterance);
            }}
            </script>
            """,
            height=0,
        )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Attendance Trend")

        if not df.empty:
            trend_df = df.dropna(subset=["date"]).copy()

            trend_df["day"] = trend_df["date"].dt.strftime(
                "%Y-%m-%d"
            )

            trend = (
                trend_df.groupby("day")
                .size()
                .rename("Attendance")
            )

            st.line_chart(trend)
        else:
            st.info("No attendance records yet.")

    with right:
        st.subheader("Recent Attendance")

        if df.empty:
            st.info("No attendance records yet.")
        else:
            display_df = df.head(10).copy()

            display_df["date"] = display_df[
                "date"
            ].dt.strftime("%Y-%m-%d")

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
            )


elif page == "Attendance Records":
    st.title("Attendance Records")

    if df.empty:
        st.info("No attendance records found.")
    else:
        search = st.text_input("Search by person name")

        view = df.copy()

        if search:
            view = view[
                view["name"].str.contains(
                    search,
                    case=False,
                    na=False,
                )
            ]

        view["date"] = view["date"].dt.strftime(
            "%Y-%m-%d"
        )

        st.dataframe(
            view,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = view.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Attendance CSV",
            data=csv_data,
            file_name="smartvision_attendance.csv",
            mime="text/csv",
        )


elif page == "Registered People":
    st.title("Registered People")

    dataset_dir = BASE / "dataset"

    people = (
        sorted(
            path.name
            for path in dataset_dir.iterdir()
            if path.is_dir()
        )
        if dataset_dir.exists()
        else []
    )

    if not people:
        st.info(
            "No registered people. "
            "Collect face images and train the model first."
        )
    else:
        for person in people:
            image_count = len(
                list((dataset_dir / person).glob("*.jpg"))
            )

            st.write(
                f"**{person}** — {image_count} JPG images"
            )


elif page == "Unknown Visitors":
    st.title("Unknown Visitors")

    if not unknown_files:
        st.info(
            "No unknown face snapshots have been saved."
        )
    else:
        cols = st.columns(3)

        for index, path in enumerate(unknown_files):
            with cols[index % 3]:
                st.image(
                    str(path),
                    caption=path.name,
                    use_container_width=True,
                )


elif page == "Settings":
    st.title("Settings")

    st.session_state.voice_enabled = st.checkbox(
        "Enable voice greetings",
        value=st.session_state.voice_enabled,
    )

    st.session_state.voice_rate = st.slider(
        "Voice speed",
        min_value=0.6,
        max_value=1.4,
        value=float(st.session_state.voice_rate),
        step=0.1,
    )

    st.info(
        "Voice playback uses the browser's speech synthesis. "
        "The browser must permit speech playback."
    )

    st.warning(
        "This dashboard processes uploaded or captured "
        "images. It does not provide a continuous live "
        "YOLO camera feed."
    )
