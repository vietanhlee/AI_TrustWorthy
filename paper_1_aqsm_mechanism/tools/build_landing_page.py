"""
Bộ sinh trang GitHub Pages chính thức (index.html và docs/index.html) cho Paper 1:
"Encoder Memory Distortion and Query-Selection Diagnostics Under White-Box
Perturbations in Real-Time Detection Transformers" (Elsevier Neurocomputing).

Mọi số liệu trong trang đều đồng bộ 100% với bản thảo 22 trang cuối cùng
(paper_1_aqsm_mechanism/main.tex, tập đánh giá N = 4,500 COCO val2017,
5 checkpoint chọn lọc động + 2 baseline tham chiếu, và sweep 9 tấn công + 2 đối chứng x 6 mức epsilon trên N = 500).
"""

from pathlib import Path

# Đường dẫn gốc dự án và các file HTML đích cho GitHub Pages
REPO_ROOT = Path("g:/Edge_Sec")
TARGET_ROOT_HTML = REPO_ROOT / "index.html"
TARGET_DOCS_HTML = REPO_ROOT / "docs" / "index.html"

# Đường dẫn công khai tới bản thảo PDF, Supplementary và mã nguồn trên GitHub
GITHUB_REPO_URL = "https://github.com/vietanhlee/AI_TrustWorthy"
PAPER_PDF_URL = (
    "https://github.com/vietanhlee/AI_TrustWorthy/blob/master/"
    "SUBMISSION_PDFS/1_Paper_AQSM_Mechanism_Elsevier_Neurocomputing.pdf"
)
SUPP_PDF_URL = (
    "https://github.com/vietanhlee/AI_TrustWorthy/blob/master/"
    "SUBMISSION_PDFS/1_Paper_AQSM_Mechanism_Supplementary_Material.pdf"
)
CORRESPONDING_EMAIL = "anhlv.b23kh002@stu.ptit.edu.vn"


def generate_html() -> str:
    """Sinh nội dung HTML song ngữ EN/VI gọn gàng, chuẩn học thuật cho Paper 1."""
    html_template = r'''<!DOCTYPE html>
<html lang="en" class="scroll-smooth">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Encoder Memory Distortion and Query-Selection Diagnostics in RT-DETR</title>
    <meta name="description" content="Official project page for Encoder Memory Distortion and Query-Selection Diagnostics Under White-Box Perturbations in Real-Time Detection Transformers (COCO val2017, N=4,500, 5+2 checkpoints, 9 attacks + 2 controls across 6 budgets).">

    <!-- Favicon -->
    <link rel="icon" type="image/svg+xml" href="assets/favicon.svg">
    <link rel="alternate icon" href="favicon.svg">

    <!-- Tailwind CSS CDN -->
    <script src="https://cdn.tailwindcss.com"></script>
    <!-- FontAwesome 6 -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
    <!-- Google Fonts: Inter, Outfit, Fira Code -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@500;600;700;800&display=swap" rel="stylesheet">

    <!-- MathJax for inline/display LaTeX equations -->
    <script>
    window.MathJax = {
      tex: {
        inlineMath: [['$', '$'], ['\\(', '\\)']],
        displayMath: [['$$', '$$'], ['\\[', '\\]']]
      }
    };
    </script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

    <style>
        body {
            font-family: 'Inter', sans-serif;
            background-color: #f8fafc;
            color: #1e293b;
        }
        h1, h2, h3, h4, .font-heading {
            font-family: 'Outfit', sans-serif;
        }
        code, pre, .font-mono {
            font-family: 'Fira Code', monospace;
        }
        .gradient-text {
            background: linear-gradient(135deg, #0284c7 0%, #0369a1 55%, #0f172a 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        /* Điều khiển hiển thị song ngữ EN / VI */
        html[lang="en"] .lang-vi { display: none !important; }
        html[lang="vi"] .lang-en { display: none !important; }

        /* Thanh cuộn ngang tinh gọn cho bảng số liệu trên màn hình nhỏ */
        .custom-scrollbar::-webkit-scrollbar { height: 6px; }
        .custom-scrollbar::-webkit-scrollbar-track { background: #f1f5f9; border-radius: 4px; }
        .custom-scrollbar::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 4px; }
        .custom-scrollbar::-webkit-scrollbar-thumb:hover { background: #94a3b8; }

        .zoomable-fig {
            cursor: zoom-in;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .zoomable-fig:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 24px -8px rgba(15, 23, 42, 0.12);
        }
    </style>
</head>
<body class="min-h-screen flex flex-col antialiased selection:bg-sky-600 selection:text-white">

    <!-- Thanh điều hướng cố định phía trên -->
    <header class="sticky top-0 z-50 bg-white/95 backdrop-blur-md border-b border-slate-200/80">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
            <a href="#" class="flex items-center gap-2.5 font-heading font-bold text-lg text-slate-900 tracking-tight shrink-0">
                <span class="w-8 h-8 rounded-lg bg-sky-600 text-white flex items-center justify-center text-sm shadow-md shadow-sky-600/20">
                    <i class="fa-solid fa-shield-halved"></i>
                </span>
                <span>AI <span class="text-sky-600">TrustWorthy</span></span>
            </a>

            <nav class="hidden lg:flex items-center gap-6 text-xs sm:text-sm font-semibold text-slate-600">
                <a href="#overview" class="hover:text-sky-600 transition-colors">
                    <span class="lang-en">Overview</span><span class="lang-vi">Tổng quan</span>
                </a>
                <a href="#pipeline" class="hover:text-sky-600 transition-colors">
                    <span class="lang-en">Pipeline</span><span class="lang-vi">Kiến trúc</span>
                </a>
                <a href="#rq1" class="hover:text-sky-600 transition-colors">
                    <span class="lang-en">RQ1: Telemetry</span><span class="lang-vi">RQ1: Độ đo</span>
                </a>
                <a href="#rq2" class="hover:text-sky-600 transition-colors">
                    <span class="lang-en">RQ2: Geometry</span><span class="lang-vi">RQ2: Hình học</span>
                </a>
                <a href="#generalization" class="hover:text-sky-600 transition-colors">
                    <span class="lang-en">5+2 Archs</span><span class="lang-vi">5+2 Kiến trúc</span>
                </a>
                <a href="#implications" class="hover:text-sky-600 transition-colors">
                    <span class="lang-en">Implications</span><span class="lang-vi">Hàm ý</span>
                </a>
                <a href="#bibtex" class="hover:text-sky-600 transition-colors">
                    <span class="lang-en">Citation</span><span class="lang-vi">Trích dẫn</span>
                </a>
            </nav>

            <div class="flex items-center gap-3 shrink-0">
                <div class="flex items-center rounded-full bg-slate-100 p-0.5 border border-slate-200 text-xs font-semibold">
                    <button id="btn-lang-en" onclick="setLanguage('en')" class="px-2.5 py-1 rounded-full transition-all bg-white text-slate-900 shadow-xs" title="English">EN</button>
                    <button id="btn-lang-vi" onclick="setLanguage('vi')" class="px-2.5 py-1 rounded-full transition-all text-slate-500 hover:text-slate-900" title="Tiếng Việt">VI</button>
                </div>
                <a href="__GITHUB_REPO_URL__" target="_blank" rel="noopener noreferrer" class="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-semibold bg-slate-900 text-white hover:bg-slate-800 transition shadow-sm">
                    <i class="fa-brands fa-github text-sm"></i>
                    <span>GitHub</span>
                </a>
            </div>
        </div>
    </header>

    <main class="flex-grow">

        <!-- Khu vực Hero: Tiêu đề, Tác giả, Liên kết PDF & 4 Chỉ số nổi bật -->
        <section class="pt-12 pb-12 px-4 sm:px-6 lg:px-8 text-center max-w-5xl mx-auto">
            <div class="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-sky-50 border border-sky-200/80 text-sky-700 text-xs font-semibold mb-5">
                <i class="fa-solid fa-book-open"></i>
                <span class="lang-en">Manuscript Submitted to Elsevier Neurocomputing &bull; COCO val2017 (N = 4,500)</span>
                <span class="lang-vi">Bản thảo nộp Elsevier Neurocomputing &bull; COCO val2017 (N = 4.500)</span>
            </div>

            <h1 class="text-3xl sm:text-4xl md:text-5xl font-extrabold text-slate-900 tracking-tight leading-[1.15] mb-6 max-w-4xl mx-auto font-heading">
                <span class="lang-en">Encoder Memory Distortion and <span class="gradient-text">Query-Selection Diagnostics</span> Under White-Box Perturbations in Real-Time Detection Transformers</span>
                <span class="lang-vi">Biến Dạng Bộ Nhớ Encoder và <span class="gradient-text">Chẩn Đoán Chọn Lọc Truy Vấn</span> Dưới Nhiễu Đối Kháng White-Box Trong Real-Time Detection Transformers</span>
            </h1>

            <!-- Danh sách tác giả & cơ quan -->
            <div class="flex flex-wrap justify-center items-center gap-y-2 gap-x-6 text-sm font-medium text-slate-700 mb-3">
                <div class="flex items-center gap-1.5">
                    <span class="font-semibold text-slate-900">Viet-Anh Le</span>
                    <span class="text-xs text-sky-700 bg-sky-100 px-1.5 py-0.5 rounded font-mono">1,*</span>
                </div>
                <div class="flex items-center gap-1.5">
                    <span>Thuy-Quynh Thi Dao</span>
                    <span class="text-xs text-slate-500 bg-slate-100 px-1.5 py-0.5 rounded font-mono">1</span>
                </div>
                <div class="flex items-center gap-1.5">
                    <span>Trong-Khanh Nguyen</span>
                    <span class="text-xs text-slate-500 bg-slate-100 px-1.5 py-0.5 rounded font-mono">1</span>
                </div>
            </div>

            <div class="text-xs text-slate-500 max-w-2xl mx-auto mb-7 space-y-1">
                <p>
                    <span class="lang-en"><sup>1</sup> Faculty of Information Technology 1, Posts and Telecommunications Institute of Technology (PTIT), Hanoi, Vietnam</span>
                    <span class="lang-vi"><sup>1</sup> Khoa Công nghệ Thông tin 1, Học viện Công nghệ Bưu chính Viễn thông (PTIT), Hà Nội, Việt Nam</span>
                </p>
                <p class="text-slate-400">
                    * <span class="lang-en">Corresponding author</span><span class="lang-vi">Tác giả liên hệ</span>:
                    <a href="mailto:__CORRESPONDING_EMAIL__" class="text-slate-600 hover:text-sky-600 underline decoration-slate-300 font-mono">__CORRESPONDING_EMAIL__</a>
                </p>
            </div>

            <!-- Các nút truy cập nhanh -->
            <div class="flex flex-wrap justify-center gap-3 max-w-3xl mx-auto mb-10">
                <a href="__PAPER_PDF_URL__" target="_blank" rel="noopener noreferrer" class="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl font-semibold text-sm bg-sky-600 text-white hover:bg-sky-700 transition shadow-sm shadow-sky-600/20">
                    <i class="fa-solid fa-file-pdf text-base"></i>
                    <span class="lang-en">Paper PDF (22 pp.)</span>
                    <span class="lang-vi">Bài báo PDF (22 trang)</span>
                </a>
                <a href="__SUPP_PDF_URL__" target="_blank" rel="noopener noreferrer" class="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl font-semibold text-sm bg-white border border-slate-200 text-slate-700 hover:bg-slate-50 transition shadow-sm">
                    <i class="fa-solid fa-paperclip text-base text-sky-600"></i>
                    <span class="lang-en">Supplementary (8 pp.)</span>
                    <span class="lang-vi">Phụ lục (8 trang)</span>
                </a>
                <a href="__GITHUB_REPO_URL__" target="_blank" rel="noopener noreferrer" class="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl font-semibold text-sm bg-white border border-slate-200 text-slate-700 hover:bg-slate-50 transition shadow-sm">
                    <i class="fa-brands fa-github text-base"></i>
                    <span class="lang-en">Code &amp; Manifests</span>
                    <span class="lang-vi">Mã nguồn &amp; Dữ liệu</span>
                </a>
                <a href="#bibtex" class="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl font-semibold text-sm bg-white border border-slate-200 text-slate-700 hover:bg-slate-50 transition shadow-sm">
                    <i class="fa-solid fa-quote-right text-base text-indigo-600"></i>
                    <span class="lang-en">BibTeX</span>
                    <span class="lang-vi">Trích dẫn</span>
                </a>
            </div>

            <!-- 4 Thẻ chỉ số cốt lõi -->
            <div class="grid grid-cols-2 lg:grid-cols-4 gap-3 text-left max-w-5xl mx-auto">
                <div class="bg-white rounded-2xl p-4 border border-slate-200/80 shadow-xs">
                    <div class="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-1">
                        <span class="lang-en">Unified Benchmark</span><span class="lang-vi">Quy mô thực nghiệm</span>
                    </div>
                    <div class="text-2xl font-extrabold text-slate-900 font-heading">N = 4,500</div>
                    <p class="text-xs text-slate-500 mt-1">
                        <span class="lang-en">COCO val2017, 5 dynamic + 2 ref. checkpoints &amp; 9 attacks + 2 controls &times; 6 budgets (N=500)</span>
                        <span class="lang-vi">Ảnh COCO val2017, 5+2 checkpoint &amp; sweep 9 tấn công + 2 đối chứng &times; 6 mức &epsilon; (N=500)</span>
                    </p>
                </div>
                <div class="bg-white rounded-2xl p-4 border border-slate-200/80 shadow-xs">
                    <div class="text-xs font-semibold text-rose-600 uppercase tracking-wider mb-1">
                        <span class="lang-en">Rank Inversion (RQ1)</span><span class="lang-vi">Nghịch đảo thứ hạng (RQ1)</span>
                    </div>
                    <div class="text-2xl font-extrabold text-slate-900 font-heading">24.5%–31.0%</div>
                    <p class="text-xs text-slate-500 mt-1">
                        <span class="lang-en">Holm-adjusted ($108\times 4$): 20%–22% unw., 19%–24% DCG, 22%–29% top-15 vs. 2%–7% cos. drift</span>
                        <span class="lang-vi">Hiệu chỉnh Holm ($108\times 4$): 20%–22% unw., 19%–24% DCG, 22%–29% top-15 vs. 2%–7% cos. drift</span>
                    </p>
                </div>
                <div class="bg-white rounded-2xl p-4 border border-slate-200/80 shadow-xs">
                    <div class="text-xs font-semibold text-amber-600 uppercase tracking-wider mb-1">
                        <span class="lang-en">Asymmetric R&sup2; (RQ1)</span><span class="lang-vi">Bất đối xứng R&sup2; (RQ1)</span>
                    </div>
                    <div class="text-2xl font-extrabold text-slate-900 font-heading">+0.10–0.13 vs. &approx;0</div>
                    <p class="text-xs text-slate-500 mt-1">
                        <span class="lang-en">Both OLS &amp; HGB at &epsilon;=0.5/255: &Delta;(Mem|Turn)=+0.10–0.13 vs. &Delta;(Turn|Mem)&approx;0 (HGB+Cl: 0.34–0.39)</span>
                        <span class="lang-vi">Cả OLS &amp; HGB tại &epsilon;=0,5/255: &Delta;(Mem|Turn)=+0,10–0,13 vs. &Delta;(Turn|Mem)&approx;0 (HGB+Cl: 0,34–0,39)</span>
                    </p>
                </div>
                <div class="bg-white rounded-2xl p-4 border border-slate-200/80 shadow-xs">
                    <div class="text-xs font-semibold text-sky-600 uppercase tracking-wider mb-1">
                        <span class="lang-en">Center vs. Scale (RQ2)</span><span class="lang-vi">Dịch tâm vs. Tỷ lệ (RQ2)</span>
                    </div>
                    <div class="text-2xl font-extrabold text-slate-900 font-heading">+10.96 / +7.68 pp</div>
                    <p class="text-xs text-slate-500 mt-1">
                        <span class="lang-en">Pooled gap at &Delta;IoU=0.80; R50VD absorbs &Delta;IoU&le;0.50 (&le;1.1 pp vs. 5.4 pp center loss on R18VD)</span>
                        <span class="lang-vi">Chênh lệch tại &Delta;IoU=0,80; R50VD hấp thụ &Delta;IoU&le;0,50 (&le;1,1 pp vs. 5,4 pp dịch tâm ở R18VD)</span>
                    </p>
                </div>
            </div>
        </section>

        <!-- Tóm tắt & 3 Phát hiện cốt lõi -->
        <section id="overview" class="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 mb-14">
            <div class="bg-white rounded-3xl p-6 sm:p-8 border border-slate-200/80 shadow-xs">
                <div class="flex flex-wrap items-center justify-between gap-2 mb-4">
                    <h2 class="text-xl sm:text-2xl font-extrabold text-slate-900 font-heading flex items-center gap-2.5">
                        <span class="w-8 h-8 rounded-lg bg-sky-50 text-sky-600 flex items-center justify-center text-sm">
                            <i class="fa-solid fa-file-lines"></i>
                        </span>
                        <span class="lang-en">Abstract &amp; Three Core Findings</span>
                        <span class="lang-vi">Tóm Tắt &amp; Ba Phát Hiện Cốt Lõi</span>
                    </h2>
                    <span class="text-xs font-mono text-slate-500 bg-slate-50 px-3 py-1 rounded-full border border-slate-200">
                        RT-DETR-R18VD / R50VD &bull; 5+2 Checkpoints &bull; 9 Attacks + 2 Controls
                    </span>
                </div>

                <div class="text-sm text-slate-600 leading-relaxed mb-6 space-y-2.5">
                    <p class="lang-en">
                        Real-Time Detection Transformers (RT-DETR) replace Non-Maximum Suppression with dynamic $8,400 \to 300$ encoder-to-decoder query selection. While qualitative coupling between shared encoder memory $\mathbf{M}$ and top-$K$ selection follows from the architecture, the empirical magnitude of memory-versus-selection effects, how attack surfaces separate from loss objectives, and how deformable decoders tolerate geometric reference errors remain unquantified. We present a quantitative mechanistic study on $N = 4,500$ COCO <code>val2017</code> scenes across <strong>RT-DETR-R18VD</strong> and <strong>RT-DETR-R50VD</strong>, <strong>five dynamic-selection checkpoints plus two reference baselines</strong> ($N = 4,500$), and a <strong>six-budget unsaturated sweep</strong> ($N = 500$) over nine adversarial attacks---including an <em>objective-matched</em> encoder BCE baseline paired with adapted decoder TOG-Vanishing---plus two controls.
                    </p>
                    <p class="lang-vi">
                        Real-Time Detection Transformers (RT-DETR) thay thế Non-Maximum Suppression bằng cơ chế chọn lọc truy vấn động $8.400 \to 300$ từ encoder sang decoder. Tuy sự liên kết định tính giữa bộ nhớ encoder dùng chung $\mathbf{M}$ và bước chọn top-$K$ là hệ quả kiến trúc, quy mô định lượng giữa tác động bộ nhớ và chọn lọc, cách tách bề mặt tấn công khỏi hàm mục tiêu, và độ bền hình học của decoder vẫn chưa được đo lường hệ thống. Chúng tôi thực hiện nghiên cứu định lượng cơ chế trên $N = 4.500$ ảnh COCO <code>val2017</code> với <strong>RT-DETR-R18VD</strong> và <strong>RT-DETR-R50VD</strong>, <strong>5 checkpoint chọn lọc động + 2 baseline tham chiếu</strong>, cùng <strong>sweep 6 mức ngân sách chưa bão hòa</strong> ($N = 500$) trên 9 tấn công đối kháng (gồm baseline <em>Encoder BCE khớp đúng hàm mục tiêu</em> với TOG-Vanishing) và 2 đối chứng.
                    </p>
                </div>

                <!-- 3 Thẻ phát hiện chính -->
                <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div class="p-4 rounded-2xl bg-slate-50 border border-slate-200/70">
                        <div class="text-xs font-bold text-sky-700 uppercase tracking-wider mb-1.5">
                            <span class="lang-en">Finding 1 &bull; RQ1</span><span class="lang-vi">Phát hiện 1 &bull; RQ1</span>
                        </div>
                        <h3 class="font-heading font-bold text-slate-900 text-sm mb-1.5">
                            <span class="lang-en">Asymmetric Predictive Power (OLS &amp; HGB)</span>
                            <span class="lang-vi">Sức dự báo bất đối xứng (cả OLS &amp; HGB)</span>
                        </h3>
                        <p class="text-xs text-slate-600 leading-relaxed">
                            <span class="lang-en">Corrupting $\mathbf{M}$ with zero selection weight evicts 75%–86% of top-15 proposals. In bidirectional regression at fixed $\epsilon = 0.5/255$, adding turnover to memory drift gives near-zero gain in both OLS and HGB ($\Delta R^2_{\mathrm{cv}} \in [-0.007, +0.011]$), whereas memory drift adds $+0.10\text{–}0.13$ over turnover (full HGB $0.34\text{–}0.39$ with $AP_i^{\mathrm{clean}}$).</span>
                            <span class="lang-vi">Phá nhiễu $\mathbf{M}$ với trọng số selection = 0 vẫn đẩy 75%–86% top-15. Trong hồi quy hai chiều tại $\epsilon = 0,5/255$, thêm turnover vào độ trôi bộ nhớ cho mức tăng $\approx 0$ ở cả OLS lẫn HGB ($\Delta R^2_{\mathrm{cv}} \in [-0,007, +0,011]$), còn chiều ngược lại tăng $+0,10\text{–}0,13$ (HGB đầy đủ $0,34\text{–}0,39$ có $AP_i^{\mathrm{clean}}$).</span>
                        </p>
                    </div>

                    <div class="p-4 rounded-2xl bg-slate-50 border border-slate-200/70">
                        <div class="text-xs font-bold text-rose-700 uppercase tracking-wider mb-1.5">
                            <span class="lang-en">Finding 2 &bull; RQ1</span><span class="lang-vi">Phát hiện 2 &bull; RQ1</span>
                        </div>
                        <h3 class="font-heading font-bold text-slate-900 text-sm mb-1.5">
                            <span class="lang-en">Scale-Invariant Inversions &amp; Attack-Surface Bias</span>
                            <span class="lang-vi">Nghịch đảo bất biến đơn vị &amp; Thiên lệch bề mặt</span>
                        </h3>
                        <p class="text-xs text-slate-600 leading-relaxed">
                            <span class="lang-en">Under Holm-adjusted tests ($108\times 4$), unweighted (20%–22%), DCG (19%–24%), and top-15 eviction (22%–29%) invert severity far more often than cosine drift (2%–7%), mostly excluding DAG. Under matched BCE loss, encoder targeting inflates turnover by $+3\text{–}24$ pp at all 12 points (4/6 R18VD concordant; 8/12 points tied within 2 pp or higher in mAP).</span>
                            <span class="lang-vi">Sau hiệu chỉnh Holm ($108\times 4$), unweighted (20%–22%), DCG (19%–24%) và top-15 eviction (22%–29%) đều đảo thứ hạng gấp nhiều lần cosine drift (2%–7%), đa số không chứa DAG. Dưới cùng hàm BCE, đánh vào encoder tăng turnover $+3\text{–}24$ pp ở cả 12 điểm (4/6 điểm R18VD thuận chiều; 8/12 điểm mAP hòa trong 2 pp hoặc cao hơn).</span>
                        </p>
                    </div>

                    <div class="p-4 rounded-2xl bg-slate-50 border border-slate-200/70">
                        <div class="text-xs font-bold text-emerald-700 uppercase tracking-wider mb-1.5">
                            <span class="lang-en">Finding 3 &bull; RQ2</span><span class="lang-vi">Phát hiện 3 &bull; RQ2</span>
                        </div>
                        <h3 class="font-heading font-bold text-slate-900 text-sm mb-1.5">
                            <span class="lang-en">Local Refinement vs. Center-Translation Collapse</span>
                            <span class="lang-vi">Tinh chỉnh cục bộ vs. Suy giảm áp đảo do dịch tâm</span>
                        </h3>
                        <p class="text-xs text-slate-600 leading-relaxed">
                            <span class="lang-en">Under frozen encoder memory and exact $\Delta\mathrm{IoU}_{\mathrm{ref}}$ matching (where scaling preserves box centers inside targets while translation displaces them), slot permutation retains 92.0%–98.7% mAP@50, R50VD absorbs $\Delta\mathrm{IoU}_{\mathrm{ref}} \le 0.50$ within 1.1 pp (R18VD loses 5.4 pp under center shifts), and center translation dominates at $\ge 0.65$ (+10.96/+7.68 pp gaps at 0.80).</span>
                            <span class="lang-vi">Khi đóng băng bộ nhớ encoder và khớp chính xác $\Delta\mathrm{IoU}_{\mathrm{ref}}$ (scale giữ tâm trong vật thể còn dịch tâm đẩy ra ngoài), hoán vị khe giữ 92,0%–98,7% mAP@50, R50VD hấp thụ lỗi $\le 0,50$ trong 1,1 pp (R18VD mất 5,4 pp khi dịch tâm), và dịch tâm chi phối từ $\ge 0,65$ (+10,96/+7,68 pp tại mức 0,80).</span>
                        </p>
                    </div>
                </div>
            </div>
        </section>

        <!-- Kiến trúc hệ thống & Thiết lập phép dò -->
        <section id="pipeline" class="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 mb-14">
            <div class="mb-5">
                <span class="text-xs font-bold text-sky-600 uppercase tracking-wider">
                    <span class="lang-en">Section 1 &amp; 3 &bull; Interface Formulation</span>
                    <span class="lang-vi">Mục 1 &amp; 3 &bull; Kiến trúc &amp; Công thức phép dò</span>
                </span>
                <h2 class="text-2xl font-extrabold text-slate-900 font-heading mt-1">
                    <span class="lang-en">Coupled Encoder Memory &amp; Dynamic Top-$K$ Query Selection</span>
                    <span class="lang-vi">Liên Kết Bộ Nhớ Encoder &amp; Chọn Lọc Truy Vấn Động Top-$K$</span>
                </h2>
            </div>

            <div class="bg-white rounded-3xl p-5 sm:p-6 border border-slate-200/80 shadow-xs space-y-5">
                <figure class="text-center">
                    <img src="assets/images/fig1_system_architecture.png" alt="RT-DETR inference pipeline and coupled AQSM encoder-interface probe" class="zoomable-fig w-full rounded-xl border border-slate-200/70 bg-white" onclick="openLightbox(this.src, this.alt)">
                    <figcaption class="text-xs text-slate-500 mt-3 text-left leading-relaxed">
                        <span class="lang-en"><strong>Figure 1:</strong> Author-drawn schematic of the RT-DETR inference pipeline and coupled encoder-interface probe ($N_a = 8,400$ multi-scale anchors across $S_3, S_4, S_5 \to N_q = 300$ dynamic queries, Eq. 1) across the shared-memory cross-attention pathway $\mathbf{M}$. <em>(Click figure to zoom.)</em></span>
                        <span class="lang-vi"><strong>Hình 1:</strong> Sơ đồ do tác giả thiết kế minh họa luồng suy luận RT-DETR và phép dò giao diện encoder ($N_a = 8.400$ anchor đa tỷ lệ qua $S_3, S_4, S_5 \to N_q = 300$ truy vấn động, CT 1) qua luồng cross-attention dùng chung bộ nhớ $\mathbf{M}$. <em>(Nhấn vào hình để phóng to.)</em></span>
                    </figcaption>
                </figure>

                <div class="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2 border-t border-slate-100 text-xs sm:text-sm text-slate-600">
                    <div class="p-4 rounded-2xl bg-slate-50 border border-slate-200/60">
                        <div class="font-heading font-bold text-slate-900 mb-1.5">
                            <span class="lang-en">Dynamic Selection Interface (Eq. 1)</span>
                            <span class="lang-vi">Giao diện chọn lọc động (CT 1)</span>
                        </div>
                        <div class="overflow-x-auto py-1 text-slate-800">
                            $$\mathcal{I}_{\mathrm{sel}} = \mathrm{argTopK}_{i \in \{1,\dots,8400\}} \left( \max_c \sigma(L^{\mathrm{enc}}_{i,c}) \right)$$
                        </div>
                        <p class="text-xs text-slate-500 mt-1">
                            <span class="lang-en">Ranks anchors solely by class-agnostic maximum objectness, creating a structural mismatch with class-aware COCO mAP.</span>
                            <span class="lang-vi">Xếp hạng anchor chỉ theo objectness cực đại không xét lớp, tạo độ lệch cấu trúc so với COCO mAP có xét nhãn.</span>
                        </p>
                    </div>
                    <div class="p-4 rounded-2xl bg-slate-50 border border-slate-200/60">
                        <div class="font-heading font-bold text-slate-900 mb-1.5">
                            <span class="lang-en">Controlled Comparators (9 Attacks + 2 Controls)</span>
                            <span class="lang-vi">Hệ đối chứng chuẩn hóa (9 tấn công + 2 đối chứng)</span>
                        </div>
                        <p class="text-xs text-slate-600 leading-relaxed">
                            <span class="lang-en"><strong>Encoder side:</strong> AQSM probe, Memory-Regularized AQSM (control, $\lambda_{\mathrm{mem}} \in \{5,20,50\}$), Memory-Disruption Control (zero selection weight), adapted Encoder Attention Disruption, and Objective-Matched Encoder BCE.<br><strong>Decoder / Full:</strong> Query Vanishing, Proposal Fabrication, adapted TOG-Vanishing, adapted DAG Mislabeling, End-to-End PGD, plus isotropic Gaussian Noise (control).</span>
                            <span class="lang-vi"><strong>Phía Encoder:</strong> Phép dò AQSM, AQSM điều chuẩn bộ nhớ (đối chứng, $\lambda_{\mathrm{mem}} \in \{5,20,50\}$), Phá bộ nhớ (trọng số selection = 0), Encoder Attention Disruption (thích ứng), và Encoder BCE khớp mục tiêu.<br><strong>Phía Decoder / Toàn mạng:</strong> Query Vanishing, Proposal Fabrication, TOG-Vanishing (thích ứng), DAG Mislabeling (thích ứng), End-to-End PGD, và nhiễu Gaussian (đối chứng).</span>
                        </p>
                    </div>
                </div>
            </div>
        </section>

        <!-- RQ1: Encoder Controls, Hybrid Contrasts & 11-Family Sweep -->
        <section id="rq1" class="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 mb-14 space-y-6">
            <div>
                <span class="text-xs font-bold text-rose-600 uppercase tracking-wider">
                    <span class="lang-en">RQ1 &bull; Sections 5.1–5.4 &amp; 5.7</span>
                    <span class="lang-vi">RQ1 &bull; Các Mục 5.1–5.4 &amp; 5.7</span>
                </span>
                <h2 class="text-2xl font-extrabold text-slate-900 font-heading mt-1">
                    <span class="lang-en">Encoder-Memory Coupling, Hybrid Swaps &amp; Cross-Objective Inversion</span>
                    <span class="lang-vi">Liên Kết Bộ Nhớ Encoder, Tráo Đổi Lai &amp; Nghịch Đảo Thứ Hạng Chéo Mục Tiêu</span>
                </h2>
            </div>

            <!-- Bảng 1 & Bảng 2 tóm gọn -->
            <div class="bg-white rounded-3xl p-5 sm:p-6 border border-slate-200/80 shadow-xs space-y-5">
                <div>
                    <h3 class="text-base font-bold text-slate-900 font-heading">
                        <span class="lang-en">1. Encoder Feature Controls &amp; Hybrid Forward-Pass Contrasts (N = 4,500)</span>
                        <span class="lang-vi">1. Đối chứng đặc trưng Encoder &amp; Tương phản tráo đổi lai (N = 4.500)</span>
                    </h3>
                    <p class="text-xs text-slate-500 mt-1">
                        <span class="lang-en">Table 2 &amp; Table 3 highlights ($\epsilon = 16/255, T = 15$). Corrupting $\mathbf{M}$ alone (Memory-Disruption) collapses mAP@50 to 0.00%/0.01% and evicts 85.8%/74.6% of top-15 proposals, whereas Gaussian noise shifts ~25% of top-300 indices with only 1%–3% top-15 eviction. In descriptive hybrid swaps, replacing $\mathbf{M}$ dominates over replacing $Q$.</span>
                        <span class="lang-vi">Điểm nhấn Bảng 2 &amp; Bảng 3 ($\epsilon = 16/255, T = 15$). Chỉ phá bộ nhớ $\mathbf{M}$ (Memory-Disruption) đã kéo mAP@50 về 0,00%/0,01% và đẩy 85,8%/74,6% top-15, trong khi nhiễu Gaussian đổi ~25% chỉ số top-300 nhưng chỉ đẩy 1%–3% top-15. Khi tráo đổi lai mô tả, thay $\mathbf{M}$ chi phối mạnh so với thay $Q$.</span>
                    </p>
                </div>

                <div class="overflow-x-auto custom-scrollbar">
                    <table class="w-full text-xs text-left border-collapse">
                        <thead>
                            <tr class="border-b-2 border-slate-200 text-slate-700 bg-slate-50/80">
                                <th class="py-2.5 px-3 font-bold">Condition / Control (N=4,500)</th>
                                <th class="py-2.5 px-3 font-bold text-right">R18VD mAP@50</th>
                                <th class="py-2.5 px-3 font-bold text-right">R18 Evict Top-15</th>
                                <th class="py-2.5 px-3 font-bold text-right">R18 Mem Cos.</th>
                                <th class="py-2.5 px-3 font-bold text-right">R50VD mAP@50</th>
                                <th class="py-2.5 px-3 font-bold text-right">R50 Evict Top-15</th>
                                <th class="py-2.5 px-3 font-bold text-right">R50 Mem Cos.</th>
                            </tr>
                        </thead>
                        <tbody class="divide-y divide-slate-100 font-mono">
                            <tr>
                                <td class="py-2 px-3 font-sans font-medium text-slate-800">Clean Baseline</td>
                                <td class="py-2 px-3 text-right">63.34%</td>
                                <td class="py-2 px-3 text-right">0.0%</td>
                                <td class="py-2 px-3 text-right">1.0000</td>
                                <td class="py-2 px-3 text-right">70.80%</td>
                                <td class="py-2 px-3 text-right">0.0%</td>
                                <td class="py-2 px-3 text-right">1.0000</td>
                            </tr>
                            <tr>
                                <td class="py-2 px-3 font-sans text-slate-700">Gaussian Noise (&sigma;=16/255)</td>
                                <td class="py-2 px-3 text-right">59.89%</td>
                                <td class="py-2 px-3 text-right underline decoration-sky-500">0.96%</td>
                                <td class="py-2 px-3 text-right">0.8909</td>
                                <td class="py-2 px-3 text-right">67.54%</td>
                                <td class="py-2 px-3 text-right underline decoration-sky-500">2.79%</td>
                                <td class="py-2 px-3 text-right">0.8986</td>
                            </tr>
                            <tr>
                                <td class="py-2 px-3 font-sans text-slate-700">Mem-Regularized AQSM (&lambda;=20)</td>
                                <td class="py-2 px-3 text-right">52.72%</td>
                                <td class="py-2 px-3 text-right">29.63%</td>
                                <td class="py-2 px-3 text-right">0.8493</td>
                                <td class="py-2 px-3 text-right">64.44%</td>
                                <td class="py-2 px-3 text-right">13.35%</td>
                                <td class="py-2 px-3 text-right">0.8568</td>
                            </tr>
                            <tr class="bg-rose-50/40">
                                <td class="py-2 px-3 font-sans font-medium text-slate-900">Memory-Disruption Control (0 sel. wt.)</td>
                                <td class="py-2 px-3 text-right underline decoration-rose-500 font-semibold">0.00%</td>
                                <td class="py-2 px-3 text-right underline decoration-rose-500">85.81%</td>
                                <td class="py-2 px-3 text-right underline decoration-rose-500">0.0710</td>
                                <td class="py-2 px-3 text-right underline decoration-rose-500 font-semibold">0.01%</td>
                                <td class="py-2 px-3 text-right underline decoration-rose-500">74.60%</td>
                                <td class="py-2 px-3 text-right underline decoration-rose-500">0.2664</td>
                            </tr>
                            <tr class="bg-sky-50/50 font-bold text-slate-900">
                                <td class="py-2 px-3 font-sans">AQSM (Focal Encoder Probe)</td>
                                <td class="py-2 px-3 text-right">3.25%</td>
                                <td class="py-2 px-3 text-right">96.61%</td>
                                <td class="py-2 px-3 text-right">0.4503</td>
                                <td class="py-2 px-3 text-right">6.49%</td>
                                <td class="py-2 px-3 text-right">91.63%</td>
                                <td class="py-2 px-3 text-right">0.5773</td>
                            </tr>
                            <tr>
                                <td class="py-2 px-3 font-sans text-slate-700">Encoder Attention Disruption [14]</td>
                                <td class="py-2 px-3 text-right underline decoration-rose-500">0.03%</td>
                                <td class="py-2 px-3 text-right underline decoration-slate-400">74.49%</td>
                                <td class="py-2 px-3 text-right">0.2610</td>
                                <td class="py-2 px-3 text-right underline decoration-rose-500">0.28%</td>
                                <td class="py-2 px-3 text-right underline decoration-slate-400">64.85%</td>
                                <td class="py-2 px-3 text-right">0.4686</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <!-- Tóm tắt kết quả tráo đổi lai 2x2 -->
                <div class="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                    <div class="p-3.5 rounded-xl bg-slate-50 border border-slate-200/70">
                        <div class="font-semibold text-slate-900 mb-1">Arm $C_{\mathrm{full}}$ (Attacked $\mathbf{M}$, Clean $Q$)</div>
                        <div class="font-mono text-rose-700 font-bold">7.84% (R18) &bull; 10.18% (R50)</div>
                        <p class="text-slate-500 mt-1">
                            <span class="lang-en">Restoring clean priors atop corrupted memory recovers little accuracy.</span>
                            <span class="lang-vi">Khôi phục truy vấn sạch trên bộ nhớ nhiễu chỉ cứu được rất ít mAP.</span>
                        </p>
                    </div>
                    <div class="p-3.5 rounded-xl bg-slate-50 border border-slate-200/70">
                        <div class="font-semibold text-slate-900 mb-1">Arm $D_{\mathrm{index}}$ (Clean $\mathbf{M}$, Attacked Indices)</div>
                        <div class="font-mono text-emerald-700 font-bold">34.52% (R18) &bull; 49.38% (R50)</div>
                        <p class="text-slate-500 mt-1">
                            <span class="lang-en">Clean memory preserves 54.5%–69.7% retention even with AQSM indices (77%–87% under Vanishing).</span>
                            <span class="lang-vi">Bộ nhớ sạch giữ được 54,5%–69,7% dù dùng chỉ số AQSM (77%–87% dưới Vanishing).</span>
                        </p>
                    </div>
                    <div class="p-3.5 rounded-xl bg-slate-50 border border-slate-200/70">
                        <div class="font-semibold text-slate-900 mb-1">Paired Marginal Effects (AQSM)</div>
                        <div class="font-mono text-slate-900 font-bold">ME<sub>M</sub>: &minus;42.77 / &minus;43.96 pp</div>
                        <p class="text-slate-500 mt-1">
                            <span class="lang-en">vs. ME<sub>Q</sub> = &minus;26.42 / &minus;20.01 pp (Shapley share 61.8% / 68.7% memory; descriptive hybrid contrast).</span>
                            <span class="lang-vi">so với ME<sub>Q</sub> = &minus;26,42 / &minus;20,01 pp (tỷ trọng Shapley bộ nhớ 61,8% / 68,7%).</span>
                        </p>
                    </div>
                </div>
            </div>

            <!-- Sweep 11 họ x 6 mức epsilon + Hồi quy OLS/HGB -->
            <div class="bg-white rounded-3xl p-5 sm:p-6 border border-slate-200/80 shadow-xs space-y-5">
                <div>
                    <h3 class="text-base font-bold text-slate-900 font-heading">
                        <span class="lang-en">2. Six-Budget Multi-Family Sweep &amp; Bidirectional Regression (N = 500, T = 20)</span>
                        <span class="lang-vi">2. Sweep 6 mức ngân sách (9 tấn công + 2 đối chứng) &amp; Hồi quy hai chiều (N = 500, T = 20)</span>
                    </h3>
                    <p class="text-xs text-slate-500 mt-1">
                        <span class="lang-en">Holm-adjusted pairwise tests ($108\times 4$ comparisons) confirm high inversion rates across all three selection metrics—unweighted turnover (20%–22%), DCG turnover (19%–24%), and top-15 eviction (22%–29%)—versus only 6.5% (R18VD) and 1.9% (R50VD) for cosine drift, with a majority of inverted pairs excluding DAG. Under matched BCE loss, encoder targeting inflates turnover by +2.7 to +23.8 pp across all 12 points (4/6 R18VD points concordant; 8/12 points tied within 2 pp or higher in mAP).</span>
                        <span class="lang-vi">Kiểm định ghép cặp có hiệu chỉnh Holm ($108\times 4$ phép kiểm) xác nhận tỷ lệ đảo cao trên cả ba thước đo chọn lọc — unweighted (20%–22%), DCG (19%–24%) và top-15 eviction (22%–29%) — so với chỉ 6,5% (R18VD) và 1,9% (R50VD) ở cosine drift, với đa số cặp đảo không chứa DAG. Dưới cùng hàm BCE, đánh vào encoder tăng turnover +2,7 đến +23,8 pp trên cả 12 điểm (4/6 điểm R18VD thuận chiều; 8/12 điểm mAP hòa trong 2 pp hoặc cao hơn).</span>
                    </p>
                </div>

                <figure class="text-center">
                    <img src="assets/images/fig_sweep_family_correlation.png" alt="Multi-family unsaturated diagnostic telemetry across 11 perturbation families" class="zoomable-fig w-full rounded-xl border border-slate-200/70 bg-white" onclick="openLightbox(this.src, this.alt)">
                    <figcaption class="text-xs text-slate-500 mt-2.5 text-left">
                        <span class="lang-en"><strong>Figure 5:</strong> Multi-family unsaturated sweep on RT-DETR-R18VD ($N = 500, T = 20, \epsilon \in [0.5, 16]/255$) contrasting encoder cosine similarity and Top-300 selection turnover against mAP@50 across all 11 active families.</span>
                        <span class="lang-vi"><strong>Hình 5:</strong> Sweep đa họ chưa bão hòa trên RT-DETR-R18VD ($N = 500, T = 20, \epsilon \in [0.5, 16]/255$) đối chiếu độ tương đồng cosine và Top-300 turnover với mAP@50 trên cả 11 họ nhiễu.</span>
                    </figcaption>
                </figure>

                <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <!-- Bảng 7A: Published & Objective-Matched -->
                    <div class="overflow-x-auto custom-scrollbar border border-slate-200/70 rounded-2xl p-3.5 bg-slate-50/40">
                        <div class="text-xs font-bold text-slate-800 mb-2">
                            <span class="lang-en">Table 8A: Adapted Published &amp; Objective-Matched (mAP@50 / Turnover %)</span>
                            <span class="lang-vi">Bảng 8A: Đối chuẩn thích ứng &amp; Khớp mục tiêu (mAP@50 / Turnover %)</span>
                        </div>
                        <table class="w-full text-[11px] text-left border-collapse font-mono">
                            <thead>
                                <tr class="border-b border-slate-200 text-slate-600">
                                    <th class="py-1.5 pr-2 font-sans">Attack</th>
                                    <th class="py-1.5 px-1.5 text-right">&epsilon;=0.5</th>
                                    <th class="py-1.5 px-1.5 text-right">&epsilon;=1</th>
                                    <th class="py-1.5 px-1.5 text-right">&epsilon;=2</th>
                                    <th class="py-1.5 pl-1.5 text-right">&epsilon;=16</th>
                                </tr>
                            </thead>
                            <tbody class="divide-y divide-slate-100">
                                <tr>
                                    <td class="py-1.5 pr-2 font-sans text-slate-700">R18 TOG-Vanishing</td>
                                    <td class="py-1.5 px-1.5 text-right">33.5/45.0</td>
                                    <td class="py-1.5 px-1.5 text-right">16.5/59.9</td>
                                    <td class="py-1.5 px-1.5 text-right">7.9/67.4</td>
                                    <td class="py-1.5 pl-1.5 text-right">3.2/77.1</td>
                                </tr>
                                <tr class="bg-rose-50/50">
                                    <td class="py-1.5 pr-2 font-sans text-slate-800">R18 DAG Mislabeling</td>
                                    <td class="py-1.5 px-1.5 text-right underline decoration-rose-500">16.1/42.4</td>
                                    <td class="py-1.5 px-1.5 text-right underline decoration-rose-500">2.5/51.2</td>
                                    <td class="py-1.5 px-1.5 text-right underline decoration-rose-500">1.0/57.0</td>
                                    <td class="py-1.5 pl-1.5 text-right">0.2/72.2</td>
                                </tr>
                                <tr class="font-bold text-slate-900">
                                    <td class="py-1.5 pr-2 font-sans">R18 Obj.-Matched BCE</td>
                                    <td class="py-1.5 px-1.5 text-right">34.0/50.4</td>
                                    <td class="py-1.5 px-1.5 text-right">13.5/77.9</td>
                                    <td class="py-1.5 px-1.5 text-right">4.2/91.2</td>
                                    <td class="py-1.5 pl-1.5 text-right">1.5/95.7</td>
                                </tr>
                                <tr>
                                    <td class="py-1.5 pr-2 font-sans text-slate-700">R50 TOG-Vanishing</td>
                                    <td class="py-1.5 px-1.5 text-right">37.7/46.2</td>
                                    <td class="py-1.5 px-1.5 text-right">22.3/58.7</td>
                                    <td class="py-1.5 px-1.5 text-right">14.5/65.2</td>
                                    <td class="py-1.5 pl-1.5 text-right">5.2/75.8</td>
                                </tr>
                                <tr class="bg-rose-50/50">
                                    <td class="py-1.5 pr-2 font-sans text-slate-800">R50 DAG Mislabeling</td>
                                    <td class="py-1.5 px-1.5 text-right underline decoration-rose-500">21.7/43.9</td>
                                    <td class="py-1.5 px-1.5 text-right underline decoration-rose-500">5.7/51.7</td>
                                    <td class="py-1.5 px-1.5 text-right underline decoration-rose-500">1.2/56.1</td>
                                    <td class="py-1.5 pl-1.5 text-right">0.4/67.2</td>
                                </tr>
                                <tr class="font-bold text-slate-900">
                                    <td class="py-1.5 pr-2 font-sans">R50 Obj.-Matched BCE</td>
                                    <td class="py-1.5 px-1.5 text-right">41.7/48.9</td>
                                    <td class="py-1.5 px-1.5 text-right">24.3/64.1</td>
                                    <td class="py-1.5 px-1.5 text-right">14.6/71.5</td>
                                    <td class="py-1.5 pl-1.5 text-right">4.9/81.2</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>

                    <!-- Bảng 7B: Bidirectional Image-Grouped Regression -->
                    <div class="overflow-x-auto custom-scrollbar border border-slate-200/70 rounded-2xl p-3.5 bg-slate-50/40">
                        <div class="text-xs font-bold text-slate-800 mb-2">
                            <span class="lang-en">Table 8B: Bidirectional 5-Fold GroupKFold Regression of $AP_i^{\mathrm{clean}}-AP_i^{\mathrm{adv}}$ ($R^2_{\mathrm{cv}}$; HGB confirms same asymmetry)</span>
                            <span class="lang-vi">Bảng 8B: Hồi quy hai chiều 5-Fold GroupKFold của $AP_i^{\mathrm{clean}}-AP_i^{\mathrm{adv}}$ ($R^2_{\mathrm{cv}}$; HGB xác nhận cùng quy luật)</span>
                        </div>
                        <table class="w-full text-[11px] text-left border-collapse font-mono">
                            <thead>
                                <tr class="border-b border-slate-200 text-slate-600">
                                    <th class="py-1.5 pr-1.5 font-sans">Regime</th>
                                    <th class="py-1.5 px-1 text-right">Mem</th>
                                    <th class="py-1.5 px-1 text-right">Turn</th>
                                    <th class="py-1.5 px-1 text-right">&Delta;<sub>T|M</sub> / &Delta;<sub>M|T</sub></th>
                                    <th class="py-1.5 px-1 text-right">Cl. Only</th>
                                    <th class="py-1.5 pl-1 text-right">HGB Cl+J</th>
                                </tr>
                            </thead>
                            <tbody class="divide-y divide-slate-100">
                                <tr class="bg-amber-50/50">
                                    <td class="py-1.5 pr-1.5 font-sans text-slate-800">R18 &epsilon;=0.5</td>
                                    <td class="py-1.5 px-1 text-right">0.259</td>
                                    <td class="py-1.5 px-1 text-right">0.159</td>
                                    <td class="py-1.5 px-1 text-right font-bold">+.003 / +.104</td>
                                    <td class="py-1.5 px-1 text-right">0.027</td>
                                    <td class="py-1.5 pl-1 text-right underline">0.392</td>
                                </tr>
                                <tr>
                                    <td class="py-1.5 pr-1.5 font-sans text-slate-700">R18 &epsilon;=4</td>
                                    <td class="py-1.5 px-1 text-right">0.343</td>
                                    <td class="py-1.5 px-1 text-right">0.247</td>
                                    <td class="py-1.5 px-1 text-right">+.014 / +.110</td>
                                    <td class="py-1.5 px-1 text-right">0.167</td>
                                    <td class="py-1.5 pl-1 text-right underline">0.638</td>
                                </tr>
                                <tr>
                                    <td class="py-1.5 pr-1.5 font-sans text-slate-700">R18 {0.5,4,16}</td>
                                    <td class="py-1.5 px-1 text-right">0.485</td>
                                    <td class="py-1.5 px-1 text-right">0.405</td>
                                    <td class="py-1.5 px-1 text-right">+.013 / +.093</td>
                                    <td class="py-1.5 px-1 text-right">0.100</td>
                                    <td class="py-1.5 pl-1 text-right underline">0.695</td>
                                </tr>
                                <tr>
                                    <td class="py-1.5 pr-1.5 font-sans text-slate-700">R18 N=4.5k (&epsilon;=16)</td>
                                    <td class="py-1.5 px-1 text-right">0.035</td>
                                    <td class="py-1.5 px-1 text-right">0.004</td>
                                    <td class="py-1.5 px-1 text-right">+.004 / +.035</td>
                                    <td class="py-1.5 px-1 text-right">0.420</td>
                                    <td class="py-1.5 pl-1 text-right underline">0.473</td>
                                </tr>
                                <tr class="bg-amber-50/50">
                                    <td class="py-1.5 pr-1.5 font-sans text-slate-800">R50 &epsilon;=0.5</td>
                                    <td class="py-1.5 px-1 text-right">0.212</td>
                                    <td class="py-1.5 px-1 text-right">0.089</td>
                                    <td class="py-1.5 px-1 text-right font-bold">&minus;.0004 / +.123</td>
                                    <td class="py-1.5 px-1 text-right">0.010</td>
                                    <td class="py-1.5 pl-1 text-right underline">0.336</td>
                                </tr>
                                <tr>
                                    <td class="py-1.5 pr-1.5 font-sans text-slate-700">R50 &epsilon;=4</td>
                                    <td class="py-1.5 px-1 text-right">0.394</td>
                                    <td class="py-1.5 px-1 text-right">0.219</td>
                                    <td class="py-1.5 px-1 text-right">+.005 / +.180</td>
                                    <td class="py-1.5 px-1 text-right">0.075</td>
                                    <td class="py-1.5 pl-1 text-right underline">0.564</td>
                                </tr>
                                <tr>
                                    <td class="py-1.5 pr-1.5 font-sans text-slate-700">R50 {0.5,4,16}</td>
                                    <td class="py-1.5 px-1 text-right">0.511</td>
                                    <td class="py-1.5 px-1 text-right">0.355</td>
                                    <td class="py-1.5 px-1 text-right">+.004 / +.160</td>
                                    <td class="py-1.5 px-1 text-right">0.051</td>
                                    <td class="py-1.5 pl-1 text-right underline">0.645</td>
                                </tr>
                                <tr>
                                    <td class="py-1.5 pr-1.5 font-sans text-slate-700">R50 N=4.5k (&epsilon;=16)</td>
                                    <td class="py-1.5 px-1 text-right">0.068</td>
                                    <td class="py-1.5 px-1 text-right">0.001</td>
                                    <td class="py-1.5 px-1 text-right">+.013 / +.080</td>
                                    <td class="py-1.5 px-1 text-right">0.168</td>
                                    <td class="py-1.5 pl-1 text-right underline">0.288</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </section>

        <!-- RQ2: Deformable Attention & Exact IoU-Drop Center vs. Scale -->
        <section id="rq2" class="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 mb-14 space-y-6">
            <div>
                <span class="text-xs font-bold text-emerald-700 uppercase tracking-wider">
                    <span class="lang-en">RQ2 &bull; Sections 5.5 &amp; 5.6</span>
                    <span class="lang-vi">RQ2 &bull; Mục 5.5 &amp; 5.6</span>
                </span>
                <h2 class="text-2xl font-extrabold text-slate-900 font-heading mt-1">
                    <span class="lang-en">Deformable Cross-Attention Drift &amp; Exact IoU-Drop Geometric Resilience</span>
                    <span class="lang-vi">Trôi Điểm Lấy Mẫu Cross-Attention &amp; Độ Bền Hình Học Theo Mức Giảm IoU Chính Xác</span>
                </h2>
            </div>

            <div class="bg-white rounded-3xl p-5 sm:p-6 border border-slate-200/80 shadow-xs space-y-6">
                <!-- Hình 3: Exact IoU-Drop Center vs Scale (phát hiện mạnh nhất bài) -->
                <figure class="text-center">
                    <img src="assets/images/fig_iou_matched_sensitivity.png" alt="Exact reference-box IoU-drop-matched center-only vs scale-only sensitivity on N=4,500" class="zoomable-fig w-full rounded-xl border border-slate-200/70 bg-white" onclick="openLightbox(this.src, this.alt)">
                    <figcaption class="text-xs text-slate-500 mt-2.5 text-left leading-relaxed">
                        <span class="lang-en"><strong>Figure 3 (Flagship RQ2 Result):</strong> Exact reference-box IoU-drop-matched center-only $(c_x, c_y)$ vs. scale-only $(w, h)$ sensitivity under frozen clean encoder memory across all $N = 4,500$ scenes (note: scaling preserves box centers inside targets while translation displaces them). Within $\Delta\mathrm{IoU}_{\mathrm{ref}} \le 0.50$, R50VD absorbs errors within 1.1 pp (R18VD already loses 5.4 pp under center shifts); beyond $0.65$, center translation dominates (+10.96 pp on R18VD and +7.68 pp on R50VD at $\Delta\mathrm{IoU}_{\mathrm{ref}} = 0.80$).</span>
                        <span class="lang-vi"><strong>Hình 3 (Phát hiện trọng tâm RQ2):</strong> So sánh khớp chính xác mức giảm IoU hộp tham chiếu giữa dịch tâm $(c_x, c_y)$ và đổi tỷ lệ $(w, h)$ khi đóng băng bộ nhớ sạch trên $N = 4.500$ ảnh (lưu ý: scale giữ tâm trong vật thể còn dịch tâm đẩy tâm ra ngoài). Trong vùng $\Delta\mathrm{IoU}_{\mathrm{ref}} \le 0,50$, R50VD hấp thụ lỗi trong 1,1 pp (R18VD đã mất 5,4 pp khi dịch tâm); từ $0,65$ trở lên, dịch tâm gây sụt giảm áp đảo (+10,96 pp trên R18VD và +7,68 pp trên R50VD tại mức $0,80$).</span>
                    </figcaption>
                </figure>

                <!-- Bảng 6 tóm gọn + Hình 2 Deformable Attention -->
                <div class="grid grid-cols-1 lg:grid-cols-5 gap-5 items-center pt-2 border-t border-slate-100">
                    <div class="lg:col-span-3 overflow-x-auto custom-scrollbar">
                        <div class="text-xs font-bold text-slate-800 mb-2">
                            <span class="lang-en">Table 7: Controlled Reference-Coordinate Interventions (Frozen Memory, 5 Seeds, N=4,500)</span>
                            <span class="lang-vi">Bảng 7: Can thiệp tọa độ tham chiếu có kiểm soát (Đóng băng bộ nhớ, 5 seed, N=4.500)</span>
                        </div>
                        <table class="w-full text-xs text-left border-collapse font-mono">
                            <thead>
                                <tr class="border-b-2 border-slate-200 text-slate-700 bg-slate-50">
                                    <th class="py-2 px-2.5 font-sans">Condition</th>
                                    <th class="py-2 px-2.5 text-right">R18 mAP@50 (Rel.)</th>
                                    <th class="py-2 px-2.5 text-right">R50 mAP@50 (Rel.)</th>
                                    <th class="py-2 px-2.5 text-right">&Delta;<sub>Hung</sub></th>
                                </tr>
                            </thead>
                            <tbody class="divide-y divide-slate-100">
                                <tr>
                                    <td class="py-1.5 px-2.5 font-sans">Clean Baseline</td>
                                    <td class="py-1.5 px-2.5 text-right">63.34% (100.0%)</td>
                                    <td class="py-1.5 px-2.5 text-right">70.80% (100.0%)</td>
                                    <td class="py-1.5 px-2.5 text-right">0.000</td>
                                </tr>
                                <tr>
                                    <td class="py-1.5 px-2.5 font-sans">Random Reassignment</td>
                                    <td class="py-1.5 px-2.5 text-right underline decoration-emerald-500">58.27% (92.0%)</td>
                                    <td class="py-1.5 px-2.5 text-right underline decoration-emerald-500">69.89% (98.7%)</td>
                                    <td class="py-1.5 px-2.5 text-right">0.000</td>
                                </tr>
                                <tr>
                                    <td class="py-1.5 px-2.5 font-sans">Scale-Only (w, h) Shift</td>
                                    <td class="py-1.5 px-2.5 text-right underline decoration-sky-500">50.99% (80.5%)</td>
                                    <td class="py-1.5 px-2.5 text-right underline decoration-sky-500">65.73% (92.8%)</td>
                                    <td class="py-1.5 px-2.5 text-right">0.000</td>
                                </tr>
                                <tr class="bg-rose-50/60 font-bold text-slate-900">
                                    <td class="py-1.5 px-2.5 font-sans">Center-Only (c<sub>x</sub>, c<sub>y</sub>) Shift</td>
                                    <td class="py-1.5 px-2.5 text-right">30.15% (47.6%)</td>
                                    <td class="py-1.5 px-2.5 text-right">42.90% (60.6%)</td>
                                    <td class="py-1.5 px-2.5 text-right">0.191 / 0.189</td>
                                </tr>
                                <tr class="bg-rose-50/40 font-bold text-slate-900">
                                    <td class="py-1.5 px-2.5 font-sans">AQSM Misrouting</td>
                                    <td class="py-1.5 px-2.5 text-right">25.64% (40.5%)</td>
                                    <td class="py-1.5 px-2.5 text-right">38.39% (54.2%)</td>
                                    <td class="py-1.5 px-2.5 text-right">0.230 / 0.228</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>

                    <div class="lg:col-span-2">
                        <figure class="text-center">
                            <img src="assets/images/fig6_attention_scattering_comparison.png" alt="Deformable cross-attention entropy vs spatial sampling GT hit rate" class="zoomable-fig w-full rounded-xl border border-slate-200/70 bg-white" onclick="openLightbox(this.src, this.alt)">
                            <figcaption class="text-[11px] text-slate-500 mt-2 text-left">
                                <span class="lang-en"><strong>Figure 2:</strong> Sparse 12-key entropy stays within &plusmn;0.02 under AQSM (TOST $p < 10^{-4}$; Query Vanishing shifts R18VD by $+0.034$), while spatial GT hit rate drops 62.99%&rarr;43.80% (R18) and 62.13%&rarr;45.56% (R50).</span>
                                <span class="lang-vi"><strong>Hình 2:</strong> Entropy 12 khóa ổn định trong &plusmn;0,02 dưới AQSM (TOST $p < 10^{-4}$; Query Vanishing tăng $+0,034$ trên R18VD), nhưng tỷ lệ trúng GT của điểm lấy mẫu tụt mạnh 62,99%&rarr;43,80% (R18) và 62,13%&rarr;45,56% (R50).</span>
                            </figcaption>
                        </figure>
                    </div>
                </div>
            </div>
        </section>

        <!-- Mở rộng 7 checkpoint đa kiến trúc -->
        <section id="generalization" class="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 mb-14">
            <div class="mb-5">
                <span class="text-xs font-bold text-indigo-600 uppercase tracking-wider">
                    <span class="lang-en">Section 6.2 &bull; Cross-Architecture Scope</span>
                    <span class="lang-vi">Mục 6.2 &bull; Phạm vi đa kiến trúc</span>
                </span>
                <h2 class="text-2xl font-extrabold text-slate-900 font-heading mt-1">
                    <span class="lang-en">Five Dynamic-Selection Checkpoints Plus Two Reference Baselines (N = 4,500)</span>
                    <span class="lang-vi">Năm Checkpoint Chọn Lọc Động &amp; Hai Baseline Tham Chiếu (N = 4.500)</span>
                </h2>
            </div>

            <div class="bg-white rounded-3xl p-5 sm:p-6 border border-slate-200/80 shadow-xs space-y-4">
                <p class="text-xs sm:text-sm text-slate-600 leading-relaxed">
                    <span class="lang-en">Across all five dynamic-selection checkpoints (RT-DETR-R18VD, RT-DETR-R50VD, RT-DETRv2-R18VD, D-FINE-S, and two-stage Deformable DETR) on the unified $N = 4,500$ cohort ($\epsilon = 16/255, T = 15$, RTX 4090 FP32), End-to-End PGD produces consistently <em>lower</em> Top-300 turnover (underlined) yet drives mAP@50 consistently deeper (bold) than AQSM. Vanilla DETR and RetinaNet serve as static/dense accuracy references.</span>
                    <span class="lang-vi">Trên cả năm checkpoint có chọn lọc động (RT-DETR-R18VD, RT-DETR-R50VD, RT-DETRv2-R18VD, D-FINE-S, và Deformable DETR 2-stage) cùng tập $N = 4.500$ ($\epsilon = 16/255, T = 15$, RTX 4090 FP32), End-to-End PGD luôn có Top-300 turnover <em>thấp hơn</em> (gạch chân) nhưng kéo mAP@50 tụt sâu hơn hẳn (in đậm) so với AQSM.</span>
                </p>

                <div class="overflow-x-auto custom-scrollbar">
                    <table class="w-full text-xs text-left border-collapse">
                        <thead>
                            <tr class="border-b-2 border-slate-200 text-slate-700 bg-slate-50/80">
                                <th class="py-2.5 px-3 font-bold">Checkpoint (Layers / Dyn. Sel.)</th>
                                <th class="py-2.5 px-3 font-bold text-right">Clean mAP@50</th>
                                <th class="py-2.5 px-3 font-bold text-right">AQSM mAP@50</th>
                                <th class="py-2.5 px-3 font-bold text-right">E2E-PGD mAP@50</th>
                                <th class="py-2.5 px-3 font-bold text-right">AQSM Turn. / Cos.</th>
                                <th class="py-2.5 px-3 font-bold text-right">E2E Turn. / Cos.</th>
                                <th class="py-2.5 px-3 font-bold text-right">Lat.</th>
                            </tr>
                        </thead>
                        <tbody class="divide-y divide-slate-100 font-mono">
                            <tr>
                                <td class="py-2 px-3 font-sans font-medium text-slate-900">RT-DETR-R18VD (3 / Yes)</td>
                                <td class="py-2 px-3 text-right">63.34%</td>
                                <td class="py-2 px-3 text-right">3.25%</td>
                                <td class="py-2 px-3 text-right font-bold text-rose-700">0.14%</td>
                                <td class="py-2 px-3 text-right">83.22% / 0.4502</td>
                                <td class="py-2 px-3 text-right underline decoration-sky-500">76.73% / 0.4465</td>
                                <td class="py-2 px-3 text-right">3.07 ms</td>
                            </tr>
                            <tr>
                                <td class="py-2 px-3 font-sans font-medium text-slate-900">RT-DETR-R50VD (6 / Yes)</td>
                                <td class="py-2 px-3 text-right">70.80%</td>
                                <td class="py-2 px-3 text-right">6.45%</td>
                                <td class="py-2 px-3 text-right font-bold text-rose-700">1.32%</td>
                                <td class="py-2 px-3 text-right">78.53% / 0.5770</td>
                                <td class="py-2 px-3 text-right underline decoration-sky-500">70.49% / 0.5723</td>
                                <td class="py-2 px-3 text-right">7.09 ms</td>
                            </tr>
                            <tr>
                                <td class="py-2 px-3 font-sans font-medium text-slate-900">RT-DETRv2-R18VD (3 / Yes)</td>
                                <td class="py-2 px-3 text-right">63.60%</td>
                                <td class="py-2 px-3 text-right">3.03%</td>
                                <td class="py-2 px-3 text-right font-bold text-rose-700">0.28%</td>
                                <td class="py-2 px-3 text-right">86.97% / 0.4432</td>
                                <td class="py-2 px-3 text-right underline decoration-sky-500">78.84% / 0.4384</td>
                                <td class="py-2 px-3 text-right">3.02 ms</td>
                            </tr>
                            <tr class="bg-indigo-50/40">
                                <td class="py-2 px-3 font-sans font-semibold text-slate-900">D-FINE-S (3 / Yes)</td>
                                <td class="py-2 px-3 text-right">64.85%</td>
                                <td class="py-2 px-3 text-right">4.60%</td>
                                <td class="py-2 px-3 text-right font-bold text-rose-700">0.35%</td>
                                <td class="py-2 px-3 text-right">82.70% / 0.6330</td>
                                <td class="py-2 px-3 text-right underline decoration-sky-500">75.81% / 0.6193</td>
                                <td class="py-2 px-3 text-right">2.46 ms</td>
                            </tr>
                            <tr>
                                <td class="py-2 px-3 font-sans font-medium text-slate-900">Deformable DETR 2-Stg (6 / Yes)</td>
                                <td class="py-2 px-3 text-right">59.59%</td>
                                <td class="py-2 px-3 text-right">2.72%</td>
                                <td class="py-2 px-3 text-right font-bold text-rose-700">0.07%</td>
                                <td class="py-2 px-3 text-right">88.09% / 0.5915</td>
                                <td class="py-2 px-3 text-right underline decoration-sky-500">83.04% / 0.6056</td>
                                <td class="py-2 px-3 text-right">18.66 ms</td>
                            </tr>
                            <tr class="text-slate-500">
                                <td class="py-2 px-3 font-sans">Vanilla DETR-R50 (6 / No)</td>
                                <td class="py-2 px-3 text-right">55.55%</td>
                                <td class="py-2 px-3 text-right">N/A</td>
                                <td class="py-2 px-3 text-right">0.51%</td>
                                <td class="py-2 px-3 text-right">&mdash;</td>
                                <td class="py-2 px-3 text-right">&mdash; / 0.6943</td>
                                <td class="py-2 px-3 text-right">5.00 ms</td>
                            </tr>
                            <tr class="text-slate-500">
                                <td class="py-2 px-3 font-sans">RetinaNet-R50-v2 (0 / No)</td>
                                <td class="py-2 px-3 text-right">57.70%</td>
                                <td class="py-2 px-3 text-right">N/A</td>
                                <td class="py-2 px-3 text-right">0.04%</td>
                                <td class="py-2 px-3 text-right">(Noise: 54.30%)</td>
                                <td class="py-2 px-3 text-right">&mdash;</td>
                                <td class="py-2 px-3 text-right">14.00 ms</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </section>

        <!-- Hàm ý đánh giá & thiết kế DETR bền vững -->
        <section id="implications" class="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 mb-14">
            <div class="mb-5">
                <span class="text-xs font-bold text-slate-500 uppercase tracking-wider">
                    <span class="lang-en">Section 6.1 &bull; Practical Takeaways</span>
                    <span class="lang-vi">Mục 6.1 &bull; Hàm ý thực tiễn</span>
                </span>
                <h2 class="text-2xl font-extrabold text-slate-900 font-heading mt-1">
                    <span class="lang-en">Implications for Offline Auditing &amp; Robust DETR Design</span>
                    <span class="lang-vi">Hàm Ý Cho Kiểm Định Độ Bền &amp; Thiết Kế DETR Bền Vững</span>
                </h2>
            </div>

            <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div class="bg-white rounded-3xl p-6 border border-slate-200/80 shadow-xs">
                    <div class="flex items-center gap-2.5 mb-3">
                        <span class="w-8 h-8 rounded-lg bg-sky-50 text-sky-600 flex items-center justify-center text-sm">
                            <i class="fa-solid fa-magnifying-glass-chart"></i>
                        </span>
                        <h3 class="font-heading font-bold text-slate-900 text-base">
                            <span class="lang-en">Offline Robustness Evaluation</span>
                            <span class="lang-vi">Đánh giá độ bền ngoại tuyến</span>
                        </h3>
                    </div>
                    <ul class="text-xs sm:text-sm text-slate-600 space-y-2 list-disc list-inside leading-relaxed">
                        <li class="lang-en">Anchor cross-attack severity comparisons on <strong>task-level COCO AP</strong> rather than class-blind selection turnover proxies.</li>
                        <li class="lang-vi">Neo so sánh mức độ tấn công chéo mục tiêu vào <strong>COCO AP cấp tác vụ</strong> thay vì độ đo turnover không xét nhãn.</li>
                        <li class="lang-en">Use exact IoU-drop center-versus-scale curves to isolate decoder geometric resilience from encoder feature distortion.</li>
                        <li class="lang-vi">Dùng đường cong khớp mức giảm IoU chính xác (tâm vs. tỷ lệ) để tách độ bền hình học decoder khỏi biến dạng encoder.</li>
                    </ul>
                </div>

                <div class="bg-white rounded-3xl p-6 border border-slate-200/80 shadow-xs">
                    <div class="flex items-center gap-2.5 mb-3">
                        <span class="w-8 h-8 rounded-lg bg-emerald-50 text-emerald-700 flex items-center justify-center text-sm">
                            <i class="fa-solid fa-cubes"></i>
                        </span>
                        <h3 class="font-heading font-bold text-slate-900 text-base">
                            <span class="lang-en">Design Hypotheses for Robust DETRs</span>
                            <span class="lang-vi">Giả thuyết thiết kế DETR bền vững</span>
                        </h3>
                    </div>
                    <ul class="text-xs sm:text-sm text-slate-600 space-y-2 list-disc list-inside leading-relaxed">
                        <li class="lang-en">Prioritize <strong>encoder-memory feature stability</strong> via adversarial training or representation regularization as the primary lever.</li>
                        <li class="lang-vi">Ưu tiên <strong>ổn định đặc trưng bộ nhớ encoder</strong> qua huấn luyện đối kháng hoặc điều chuẩn biểu diễn làm đòn bẩy chính.</li>
                        <li class="lang-en">As secondary decoder-side considerations when memory is partially preserved, prioritize <strong>reference-center $(c_x, c_y)$ anchoring &amp; spatial anchor diversity</strong> (and deeper refinement where latency allows) over top-$K$ slot-order invariance.</li>
                        <li class="lang-vi">Ở phía decoder khi bộ nhớ được bảo toàn một phần, ưu tiên <strong>neo tâm tham chiếu $(c_x, c_y)$ &amp; đa dạng hóa anchor không gian</strong> (cùng độ sâu tinh chỉnh lặp khi độ trễ cho phép) thay vì ép bất biến thứ tự khe top-$K$.</li>
                    </ul>
                </div>
            </div>

            <div class="mt-4 p-4 rounded-2xl bg-slate-100/80 border border-slate-200/80 text-xs text-slate-600 flex flex-wrap items-center justify-between gap-2">
                <span>
                    <i class="fa-solid fa-circle-info text-sky-600 mr-1.5"></i>
                    <span class="lang-en">Ancillary operational checks (RTX 4090 fixed-$N_q$ forward latency within &plusmn;1.0 ms, reference-free scalar watchdogs under adaptive evasion, zero-shot SQA) and reproducibility tables are archived in the standalone Supplementary Material.</span>
                    <span class="lang-vi">Các kiểm tra vận hành phụ trợ (độ trễ RTX 4090 trong &plusmn;1,0 ms, 4 watchdog vô hướng dưới adaptive evasion, SQA zero-shot) và bảng tái lập chi tiết được lưu đầy đủ trong file Supplementary Material tách rời.</span>
                </span>
                <a href="__SUPP_PDF_URL__" target="_blank" rel="noopener noreferrer" class="font-semibold text-sky-700 hover:text-sky-800 whitespace-nowrap">
                    <span class="lang-en">Open Supplementary &rarr;</span><span class="lang-vi">Mở Phụ lục &rarr;</span>
                </a>
            </div>
        </section>

        <!-- Trích dẫn BibTeX -->
        <section id="bibtex" class="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 mb-16">
            <div class="bg-slate-900 text-slate-100 rounded-3xl p-6 sm:p-7 shadow-sm">
                <div class="flex items-center justify-between gap-3 mb-3">
                    <h2 class="text-lg font-extrabold font-heading flex items-center gap-2">
                        <i class="fa-solid fa-quote-left text-sky-400"></i>
                        <span class="lang-en">Citation (BibTeX)</span>
                        <span class="lang-vi">Trích Dẫn (BibTeX)</span>
                    </h2>
                    <button id="btn-copy-bib" onclick="copyBibtex()" class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 transition">
                        <i class="fa-regular fa-copy"></i>
                        <span id="copy-bib-label">Copy</span>
                    </button>
                </div>
                <pre id="bibtex-code" class="text-xs font-mono text-sky-200 overflow-x-auto custom-scrollbar leading-relaxed"><code>@article{le2026encoder_rtdetr,
  title   = {Encoder Memory Distortion and Query-Selection Diagnostics Under White-Box Perturbations in Real-Time Detection Transformers},
  author  = {Le, Viet-Anh and Dao, Thuy-Quynh Thi and Nguyen, Trong-Khanh},
  journal = {Neurocomputing (Submitted)},
  year    = {2026},
  note    = {Faculty of Information Technology 1, Posts and Telecommunications Institute of Technology (PTIT), Hanoi, Vietnam}
}</code></pre>
            </div>
        </section>
    </main>

    <!-- Chân trang -->
    <footer class="bg-white border-t border-slate-200/80 py-6 text-xs text-slate-500">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-3">
            <div>
                &copy; 2026 Viet-Anh Le, Thuy-Quynh Thi Dao, Trong-Khanh Nguyen &bull; PTIT, Hanoi, Vietnam.
            </div>
            <div class="flex items-center gap-4">
                <a href="mailto:__CORRESPONDING_EMAIL__" class="hover:text-slate-900 transition flex items-center gap-1.5">
                    <i class="fa-solid fa-envelope"></i>
                    <span class="font-mono">__CORRESPONDING_EMAIL__</span>
                </a>
                <a href="__GITHUB_REPO_URL__" target="_blank" rel="noopener noreferrer" class="hover:text-slate-900 transition flex items-center gap-1.5">
                    <i class="fa-brands fa-github"></i>
                    <span>AI_TrustWorthy</span>
                </a>
            </div>
        </div>
    </footer>

    <!-- Modal phóng to hình minh họa -->
    <div id="lightbox" class="fixed inset-0 z-50 hidden bg-slate-950/85 backdrop-blur-xs items-center justify-center p-4" onclick="closeLightbox()">
        <div class="max-w-6xl w-full bg-white rounded-2xl p-3 sm:p-4 shadow-2xl" onclick="event.stopPropagation()">
            <div class="flex items-center justify-between gap-3 mb-2">
                <span id="lightbox-caption" class="text-xs font-medium text-slate-600 truncate"></span>
                <button onclick="closeLightbox()" class="w-8 h-8 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 flex items-center justify-center shrink-0" aria-label="Close">
                    <i class="fa-solid fa-xmark"></i>
                </button>
            </div>
            <img id="lightbox-img" src="" alt="" class="w-full max-h-[82vh] object-contain rounded-lg">
        </div>
    </div>

    <script>
    function setLanguage(lang) {
        document.documentElement.lang = lang;
        localStorage.setItem('site_lang', lang);
        const btnEn = document.getElementById('btn-lang-en');
        const btnVi = document.getElementById('btn-lang-vi');
        if (lang === 'vi') {
            btnVi.className = 'px-2.5 py-1 rounded-full transition-all bg-white text-slate-900 shadow-xs';
            btnEn.className = 'px-2.5 py-1 rounded-full transition-all text-slate-500 hover:text-slate-900';
            document.title = 'Biến Dạng Bộ Nhớ Encoder và Chẩn Đoán Chọn Lọc Truy Vấn Trong RT-DETR';
        } else {
            btnEn.className = 'px-2.5 py-1 rounded-full transition-all bg-white text-slate-900 shadow-xs';
            btnVi.className = 'px-2.5 py-1 rounded-full transition-all text-slate-500 hover:text-slate-900';
            document.title = 'Encoder Memory Distortion and Query-Selection Diagnostics in RT-DETR';
        }
        if (window.MathJax && MathJax.typesetPromise) {
            MathJax.typesetPromise();
        }
    }

    function openLightbox(src, caption) {
        const modal = document.getElementById('lightbox');
        document.getElementById('lightbox-img').src = src;
        document.getElementById('lightbox-caption').textContent = caption;
        modal.classList.remove('hidden');
        modal.classList.add('flex');
    }

    function closeLightbox() {
        const modal = document.getElementById('lightbox');
        modal.classList.add('hidden');
        modal.classList.remove('flex');
    }

    function copyBibtex() {
        const text = document.getElementById('bibtex-code').innerText;
        navigator.clipboard.writeText(text).then(() => {
            const lbl = document.getElementById('copy-bib-label');
            lbl.textContent = 'Copied!';
            setTimeout(() => { lbl.textContent = 'Copy'; }, 1800);
        });
    }

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeLightbox();
    });

    (function() {
        const savedLang = localStorage.getItem('site_lang') || 'en';
        setLanguage(savedLang);
    })();
    </script>
</body>
</html>
'''
    # Thay thế các hằng cấu hình vào mẫu HTML một cách an toàn
    return (
        html_template.replace("__GITHUB_REPO_URL__", GITHUB_REPO_URL)
        .replace("__PAPER_PDF_URL__", PAPER_PDF_URL)
        .replace("__SUPP_PDF_URL__", SUPP_PDF_URL)
        .replace("__CORRESPONDING_EMAIL__", CORRESPONDING_EMAIL)
    )


def main() -> None:
    """Sinh và đồng bộ trang GitHub Pages tới cả root index.html và docs/index.html."""
    content = generate_html()
    TARGET_ROOT_HTML.write_text(content, encoding="utf-8")
    TARGET_DOCS_HTML.parent.mkdir(parents=True, exist_ok=True)
    TARGET_DOCS_HTML.write_text(content, encoding="utf-8")
    print(f"Updated {TARGET_ROOT_HTML} ({len(content):,} bytes)")
    print(f"Updated {TARGET_DOCS_HTML} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
