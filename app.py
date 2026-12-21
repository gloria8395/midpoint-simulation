import io
import math
import os

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="中點法－影像平滑",
    layout="wide"
)

font_candidates = [
    "Microsoft JhengHei",
    "Microsoft YaHei",
    "Noto Sans CJK TC",
    "Noto Sans CJK SC",
    "Noto Sans TC",
    "PingFang TC",
    "Heiti TC",
    "SimHei",
    "Arial Unicode MS"
]

installed_fonts = {
    font.name for font in fm.fontManager.ttflist
}

selected_font = next(
    (font for font in font_candidates if font in installed_fonts),
    None
)

if selected_font is None:
    font_paths = [
        "C:/Windows/Fonts/msjh.ttc",
        "C:/Windows/Fonts/msjhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf"
    ]

    for font_path in font_paths:
        if os.path.exists(font_path):
            fm.fontManager.addfont(font_path)
            selected_font = fm.FontProperties(
                fname=font_path
            ).get_name()
            break

if selected_font:
    plt.rcParams["font.family"] = selected_font

plt.rcParams["axes.unicode_minus"] = False


st.title("顯式中點法應用於影像平滑與模糊")

st.caption(
    "以熱擴散方程式建立影像平滑模型，"
    "並使用二階 Runge–Kutta 顯式中點法進行時間迭代。"
)


with st.expander("操作流程與數學模型", expanded=True):

    st.markdown(
        """
1. 上傳圖片，系統會轉換成灰階影像。
2. 設定雜訊強度、擴散係數、時間步長與總模擬時間。
3. 系統以熱擴散方程式建立空間離散模型，再用顯式中點法逐步更新影像。
4. 查看圖片比較、迭代資料、誤差指標與步長收斂分析。

        **熱擴散方程式**
        """
    )

    st.latex(
        r"\frac{\partial I}{\partial t}"
        r"=\alpha\left("
        r"\frac{\partial^2 I}{\partial x^2}"
        r"+\frac{\partial^2 I}{\partial y^2}"
        r"\right)"
    )

    st.markdown("**空間離散後**")

    st.latex(
        r"\frac{d\mathbf{I}}{dt}=F(\mathbf{I})"
    )

    st.markdown("**顯式中點法**")

    st.latex(r"k_1=F(\mathbf{I}_n)")

    st.latex(
        r"\mathbf{I}_{mid}"
        r"=\mathbf{I}_n+\frac{h}{2}k_1"
    )

    st.latex(r"k_2=F(\mathbf{I}_{mid})")

    st.latex(
        r"\mathbf{I}_{n+1}"
        r"=\mathbf{I}_n+hk_2"
    )

    st.markdown(
        "其中，h 為時間步長，α 為擴散係數。"
    )


def load_grayscale(uploaded_file, max_side=384):

    image = Image.open(uploaded_file).convert("L")

    if max(image.size) > max_side:

        scale = max_side / max(image.size)

        new_size = (
            max(2, int(image.width * scale)),
            max(2, int(image.height * scale))
        )

        image = image.resize(
            new_size,
            Image.Resampling.LANCZOS
        )

    return np.asarray(
        image,
        dtype=np.float64
    ) / 255.0


# Laplacian 空間離散化

def laplacian(image):

    padded = np.pad(
        image,
        ((1, 1), (1, 1)),
        mode="edge"
    )

    return (
        padded[1:-1, 2:]
        + padded[1:-1, :-2]
        + padded[2:, 1:-1]
        + padded[:-2, 1:-1]
        - 4.0 * padded[1:-1, 1:-1]
    )


def slope(image, alpha):

    return alpha * laplacian(image)


# 顯式中點法

def midpoint_step(image, h, alpha):

    k1 = slope(image, alpha)

    midpoint = image + 0.5 * h * k1

    k2 = slope(midpoint, alpha)

    next_image = image + h * k2

    return (
        np.clip(next_image, 0.0, 1.0),
        k1,
        midpoint,
        k2
    )


def run_solver(
    initial,
    alpha,
    total_time,
    steps,
    keep_history=False
):

    h = total_time / steps

    current = initial.copy()

    rows = []
    snapshots = []

    for n in range(steps + 1):

        if (
            n == 0
            or n == steps
            or n % max(1, steps // 20) == 0
        ):

            rows.append({
                "迭代步數 n": n,
                "時間 t": n * h,
                "平均亮度": float(np.mean(current)),
                "影像標準差": float(np.std(current)),
                "相鄰輸出變化量": (
                    0.0
                    if n == 0
                    else float(
                        np.mean(
                            np.abs(current - previous)
                        )
                    )
                )
            })

            if keep_history:
                snapshots.append(
                    (n, current.copy())
                )

        if n < steps:

            previous = current

            current, _, _, _ = midpoint_step(
                current,
                h,
                alpha
            )

    return (
        current,
        pd.DataFrame(rows),
        h,
        snapshots
    )


def mse(reference, estimate):

    return float(
        np.mean((reference - estimate) ** 2)
    )


def psnr(reference, estimate):

    value = mse(reference, estimate)

    if value == 0:
        return float("inf")

    return float(
        10.0 * np.log10(1.0 / value)
    )


def convergence_study(
    initial,
    alpha,
    total_time,
    base_steps
):

    solutions = []

    for multiplier in (1, 2, 4):

        result, _, h, _ = run_solver(
            initial,
            alpha,
            total_time,
            base_steps * multiplier,
            keep_history=False
        )

        solutions.append(
            (multiplier, h, result)
        )

    coarse = solutions[0][2]
    medium = solutions[1][2]
    fine = solutions[2][2]

    d1 = float(
        np.linalg.norm(coarse - medium)
    )

    d2 = float(
        np.linalg.norm(medium - fine)
    )

    if d1 > 0 and d2 > 0:

        order = math.log(d1 / d2, 2)

    else:

        order = float("nan")

    estimated_error = d2 / 3.0

    table = pd.DataFrame([
        {
            "計算組別": "h",
            "時間步長": solutions[0][1],
            "迭代次數": base_steps,
            "與最細步長結果的差異量":
                float(np.linalg.norm(coarse - fine))
        },
        {
            "計算組別": "h/2",
            "時間步長": solutions[1][1],
            "迭代次數": base_steps * 2,
            "與最細步長結果的差異量": d2
        },
        {
            "計算組別": "h/4",
            "時間步長": solutions[2][1],
            "迭代次數": base_steps * 4,
            "與最細步長結果的差異量": 0.0
        }
    ])

    return (
        table,
        order,
        estimated_error,
        solutions
    )


with st.sidebar:

    st.header("模擬參數")

    uploaded = st.file_uploader(
        "上傳圖片",
        type=["png", "jpg", "jpeg", "bmp"]
    )

    noise_sigma = st.slider(
        "高斯雜訊標準差",
        0.0, 0.20, 0.06, 0.01
    )

    seed = st.number_input(
        "雜訊隨機種子",
        min_value=0,
        max_value=99999,
        value=42,
        step=1
    )

    alpha = st.slider(
        "擴散係數 α",
        0.05, 1.00, 0.20, 0.05
    )

    total_time = st.slider(
        "總擴散時間 T",
        0.10, 2.00, 0.80, 0.10
    )

    base_steps = st.slider(
        "基準迭代次數 N",
        4, 100, 20, 4
    )

    run_button = st.button(
        "開始模擬",
        type="primary",
        use_container_width=True
    )


if uploaded is None:

    st.info(
        "請先從左側上傳一張圖片，再設定參數並開始模擬。"
    )

    st.stop()


try:

    original = load_grayscale(uploaded)

except Exception as exc:

    st.error(f"圖片讀取失敗：{exc}")

    st.stop()


rng = np.random.default_rng(int(seed))

noise = rng.normal(
    0.0,
    noise_sigma,
    original.shape
)

noisy = np.clip(
    original + noise,
    0.0,
    1.0
)


effective_h = total_time / base_steps

st.sidebar.caption(
    f"本次基準時間步長 h = {effective_h:.5f}"
)

st.sidebar.caption(
    f"穩定性檢查：αh = {alpha * effective_h:.5f}，建議不超過 0.25。"
)

if alpha * effective_h > 0.25:

    st.warning(
        "目前 αh 大於 0.25，可能不符合此二維五點差分模型的顯式中點法穩定步長限制。"
        "請增加迭代次數 N 或降低擴散係數 α，再執行模擬。"
    )

    st.stop()


if not run_button:

    st.info(
        "參數設定完成後，按下左側「開始模擬」即可執行。"
    )

    st.stop()


with st.spinner(
    "正在進行中點法迭代與收斂性分析..."
):

    processed, iteration_table, h, _ = run_solver(
        noisy,
        alpha,
        total_time,
        base_steps,
        keep_history=True
    )

    (
        convergence_table,
        observed_order,
        estimated_error,
        convergence_solutions
    ) = convergence_study(
        noisy,
        alpha,
        total_time,
        base_steps
    )


# 取得最後一次迭代的中點法計算資料

previous_image, _, _, _ = run_solver(
    noisy,
    alpha,
    total_time,
    base_steps - 1,
    keep_history=False
)

_, k1, midpoint_image, k2 = midpoint_step(
    previous_image,
    h,
    alpha
)


tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "一、圖片比較",
    "二、數值計算與中點法原理",
    "三、數值迭代結果",
    "四、誤差分析",
    "五、收斂性分析",
    "六、結果下載"
])

with tab1:

    st.subheader("一、圖片比較")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.image(
            original,
            caption="原始灰階圖片",
            clamp=True,
            use_container_width=True
        )

    with c2:

        st.image(
            noisy,
            caption="加入高斯雜訊後",
            clamp=True,
            use_container_width=True
        )

    with c3:

        st.image(
            processed,
            caption="中點法平滑結果",
            clamp=True,
            use_container_width=True
        )


with tab2:

    st.subheader("二、數值計算與中點法原理")

    st.markdown(
        f"""
        本次使用 **α = {alpha:.3f}、h = {h:.5f}、
        總時間 T = {total_time:.3f}、迭代次數 N = {base_steps}**。
        """
    )

    st.write(
        "對每一個像素位置，先利用周圍四個相鄰像素計算離散 Laplacian，"
        "再依序計算 k₁、中點預測值與 k₂，最後更新影像。"
    )

    with st.expander(
        "查看一次中點法迭代的數值內容"
    ):

        st.latex(r"k_1=F(I_n)")

        st.write(
            f"k₁ 平均值：{np.mean(k1):.8f}；"
            f"k₁ 標準差：{np.std(k1):.8f}"
        )

        st.latex(
            r"I_{mid}=I_n+\frac{h}{2}k_1"
        )

        st.write(
            f"中點預測影像平均亮度："
            f"{np.mean(midpoint_image):.8f}"
        )

        st.latex(r"k_2=F(I_{mid})")

        st.write(
            f"k₂ 平均值：{np.mean(k2):.8f}；"
            f"k₂ 標準差：{np.std(k2):.8f}"
        )

        st.latex(
            r"I_{n+1}=I_n+hk_2"
        )

        st.caption(
            "以上顯示最後一次迭代前的斜率與中點預測資料；"
            "影像更新時會將像素值限制在 [0, 1]。"
        )


with tab3:

    st.subheader("三、數值迭代結果")

    st.dataframe(
        iteration_table,
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots()

    ax.plot(
        iteration_table["時間 t"],
        iteration_table["平均亮度"],
        marker="o",
        label="平均亮度"
    )

    ax.set_xlabel("擴散時間")
    ax.set_ylabel("平均亮度")
    ax.set_title("平均亮度隨擴散時間變化")

    ax.grid(True, alpha=0.3)

    ax.legend()

    st.pyplot(fig)

    plt.close(fig)


with tab4:

    st.subheader("四、誤差分析")

    mse_noisy = mse(
        original,
        noisy
    )

    mse_processed = mse(
        original,
        processed
    )

    psnr_noisy = psnr(
        original,
        noisy
    )

    psnr_processed = psnr(
        original,
        processed
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "雜訊影像 MSE",
        f"{mse_noisy:.6f}"
    )

    m2.metric(
        "平滑影像 MSE",
        f"{mse_processed:.6f}"
    )

    m3.metric(
        "雜訊影像 PSNR",
        f"{psnr_noisy:.2f} dB"
    )

    m4.metric(
        "平滑影像 PSNR",
        f"{psnr_processed:.2f} dB"
    )

    st.caption(
        "此處以尚未加雜訊的原始圖片作為參考影像，因此可計算 MSE 與 PSNR。"
        "平滑後不一定在所有圖片與參數下都會改善指標；"
        "過度平滑也可能造成細節流失。"
    )


with tab5:

    st.subheader("五、收斂性分析")

    st.dataframe(
        convergence_table,
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "觀察到的收斂階數 p",
            (
                f"{observed_order:.4f}"
                if np.isfinite(observed_order)
                else "無法估計"
            )
        )

    with col2:

        st.metric(
            "最細步長 Richardson 誤差估計",
            f"{estimated_error:.6e}"
        )


    fig, ax = plt.subplots(figsize=(7, 4.2))

    h_coarse = total_time / base_steps
    h_medium = total_time / (base_steps * 2)

    diff_coarse_medium = float(
        np.linalg.norm(
            convergence_solutions[0][2] -
            convergence_solutions[1][2]
        )
    )
    diff_medium_fine = float(
        np.linalg.norm(
            convergence_solutions[1][2] -
            convergence_solutions[2][2]
        )
    )

    # 依步長由小到大排列（h/2 -> h），避免兩點對數刻度壓縮與次刻度重疊
    x_pos = [0, 1]
    y_vals = [diff_medium_fine, diff_coarse_medium]
    x_labels = [
        f"h/2\n({h_medium:.4f})",
        f"h\n({h_coarse:.4f})"
    ]

    ax.plot(
        x_pos,
        y_vals,
        marker="o",
        markersize=8,
        linewidth=2.2,
        color="#1f77b4",
        label="相鄰步長數值解差異"
    )

    for x_i, y_i in zip(x_pos, y_vals):
        ax.annotate(
            f"{y_i:.3e}",
            xy=(x_i, y_i),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.35, 1.35)

    if max(y_vals) > 0:
        ax.set_ylim(0, max(y_vals) * 1.28)

    ax.yaxis.set_major_formatter(
        ticker.ScalarFormatter(useMathText=True)
    )
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    ax.set_xlabel("時間步長組別")
    ax.set_ylabel("相鄰步長數值解差異 (L2 範數)")
    ax.set_title("時間步長與數值解收斂關係")

    ax.grid(
        True,
        axis="y",
        linestyle="--",
        alpha=0.4
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="upper left")
    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


    st.markdown(
        """
        **判讀方式：**

        若步長逐漸縮小時，數值解之間的差異也逐漸下降，
        代表計算結果呈現收斂趨勢。

        顯式中點法是二階時間積分方法；
        在穩定且解足夠平滑的條件下，
        誤差理論上具有二階收斂特性。

        本頁的收斂階數是以三組離散解的差異估算，
        實際數值可能受到空間離散誤差、邊界處理與浮點運算影響。
        """
    )


with tab6:

    st.subheader("六、結果下載")

    buffer = io.BytesIO()

    Image.fromarray(
        np.uint8(
            np.clip(processed, 0, 1) * 255
        )
    ).save(
        buffer,
        format="PNG"
    )

    st.download_button(
        "下載平滑後圖片",
        data=buffer.getvalue(),
        file_name="midpoint_smoothed.png",
        mime="image/png"
    )

    csv_data = iteration_table.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        "下載迭代資料 CSV",
        data=csv_data,
        file_name="iteration_results.csv",
        mime="text/csv"
    )