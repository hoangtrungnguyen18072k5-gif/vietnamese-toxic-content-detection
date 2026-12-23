// main.js - Client Controller for Vietnamese Hate Speech Detection (PhoBERT SOTA)
// Đại học Công Thương TP.HCM (HUIT)

document.addEventListener('DOMContentLoaded', () => {
  initThemeToggle();
  initNeuralCanvas();
  initTabs();
  initPlayground();
  initOcrEngine();
  initBatchProcessing();
  initHistoryAndStats();
  initScrollFeatures();
  initViolationOverlay();
  initComparisonPlayground();
});

// -------------------------------------------------------------
// 1. NEURAL PARTICLE CANVAS BACKGROUND (DYNAMIC ANIMATION)
// -------------------------------------------------------------

// -------------------------------------------------------------
// 0. THEME SWITCHER (DARK / LIGHT DUAL THEME)
// -------------------------------------------------------------
function initThemeToggle() {
  const btnThemeToggle = document.getElementById('btnThemeToggle');
  const themeToggleIcon = document.getElementById('themeToggleIcon');
  const themeToggleText = document.getElementById('themeToggleText');

  const savedTheme = localStorage.getItem('huit_ai_theme') || 'light';
  applyTheme(savedTheme);

  if (btnThemeToggle) {
    btnThemeToggle.addEventListener('click', () => {
      const currentTheme = document.documentElement.getAttribute('data-theme') || 'dark';
      const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
      applyTheme(newTheme);
      showToast(`Đã chuyển sang ${newTheme === 'dark' ? 'Chế độ Tối (Cyber AI)' : 'Chế độ Sáng (Academic Clean)'}`, 'info');
    });
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('huit_ai_theme', theme);
    if (themeToggleIcon && themeToggleText) {
      if (theme === 'dark') {
        themeToggleIcon.textContent = '🌙';
        themeToggleText.textContent = 'Chế Độ Tối';
      } else {
        themeToggleIcon.textContent = '☀️';
        themeToggleText.textContent = 'Chế Độ Sáng';
      }
    }
  }
}

function initNeuralCanvas() {
  const canvas = document.getElementById('neuralCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  let width = (canvas.width = window.innerWidth);
  let height = (canvas.height = window.innerHeight);

  window.addEventListener('resize', () => {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
  });

  const particleCount = Math.min(Math.floor((width * height) / 22000), 65);
  const particles = [];

  for (let i = 0; i < particleCount; i++) {
    particles.push({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 0.6,
      vy: (Math.random() - 0.5) * 0.6,
      radius: Math.random() * 2 + 1,
      color: Math.random() > 0.5 ? 'rgba(56, 189, 248, ' : 'rgba(96, 165, 250, '
    });
  }

  let mouseX = -1000;
  let mouseY = -1000;
  window.addEventListener('mousemove', (e) => {
    mouseX = e.clientX;
    mouseY = e.clientY;
  });

  function animate() {
    ctx.clearRect(0, 0, width, height);

    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      p.x += p.vx;
      p.y += p.vy;

      if (p.x < 0 || p.x > width) p.vx *= -1;
      if (p.y < 0 || p.y > height) p.vy *= -1;

      // Draw particle
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
      ctx.fillStyle = p.color + '0.6)';
      ctx.fill();

      // Connect near particles
      for (let j = i + 1; j < particles.length; j++) {
        const p2 = particles[j];
        const dx = p.x - p2.x;
        const dy = p.y - p2.y;
        const dist = Math.sqrt(dx * dx + dy * dy);

        if (dist < 130) {
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(p2.x, p2.y);
          const alpha = (1 - dist / 130) * 0.18;
          ctx.strokeStyle = `rgba(56, 189, 248, ${alpha})`;
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      }

      // Mouse subtle interaction
      const mdx = p.x - mouseX;
      const mdy = p.y - mouseY;
      const mdist = Math.sqrt(mdx * mdx + mdy * mdy);
      if (mdist < 100) {
        p.x += mdx * 0.02;
        p.y += mdy * 0.02;
      }
    }

    requestAnimationFrame(animate);
  }

  animate();
}

// -------------------------------------------------------------
// 2. TOAST NOTIFICATION SYSTEM
// -------------------------------------------------------------
function showToast(message, type = 'info') {
  const container = document.getElementById('toastContainer');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  const icon = type === 'danger' ? '⚠️' : (type === 'success' ? '✅' : 'ℹ️');
  toast.innerHTML = `<span>${icon}</span> <span>${message}</span>`;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(60px)';
    toast.style.transition = 'all 0.3s ease';
    setTimeout(() => toast.remove(), 300);
  }, 4200);
}

// -------------------------------------------------------------
// 3. NAVIGATION TABS CONTROLLER
// -------------------------------------------------------------
function initTabs() {
  const tabs = Array.from(document.querySelectorAll('.nav-tab'));
  const panes = Array.from(document.querySelectorAll('.tab-pane'));
  let currentIndex = 0;

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => {
      const targetId = tab.getAttribute('data-tab');
      const targetPane = document.getElementById(targetId);
      if (!targetPane) return;

      const direction = index >= currentIndex ? 'right' : 'left';
      currentIndex = index;

      // Update tab buttons
      tabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');

      // Animate pane transition
      panes.forEach(p => {
        p.classList.remove('active', 'slide-enter-right', 'slide-enter-left');
      });

      targetPane.classList.add('active');
      if (direction === 'right') {
        targetPane.classList.add('slide-enter-right');
      } else {
        targetPane.classList.add('slide-enter-left');
      }

      // Smooth scroll to top of workspace
      const navTabsEl = document.getElementById('navTabs');
      if (navTabsEl && window.scrollY > 350) {
        navTabsEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }

      if (targetId === 'tab-metrics' || targetId === 'tab-history') {
        loadHistory();
        loadStats();
      }
    });
  });

  // Shortcut button on top header hero
  const btnHeaderHistory = document.getElementById('btnHeaderHistory');
  if (btnHeaderHistory) {
    btnHeaderHistory.addEventListener('click', () => {
      const tabHistoryBtn = document.querySelector('button[data-tab="tab-history"]');
      if (tabHistoryBtn) {
        tabHistoryBtn.click();
      }
    });
  }
}

// -------------------------------------------------------------
// 4. RADIAL GAUGE ANIMATION HELPER
// -------------------------------------------------------------
function updateRadialGauge(confidencePct, label) {
  const circle = document.getElementById('gaugeCircle');
  if (!circle) return;

  // circumference = 2 * PI * r = 2 * 3.14159 * 42 ~= 263.89
  const circumference = 264;
  const offset = circumference - (confidencePct / 100) * circumference;
  circle.style.strokeDashoffset = offset;

  if (label === 'HATE') {
    circle.style.stroke = '#f43f5e';
  } else if (label === 'OFFENSIVE') {
    circle.style.stroke = '#fbbf24';
  } else {
    circle.style.stroke = '#00f5a0';
  }
}

// -------------------------------------------------------------
// 5. TAB 1: TEXT PLAYGROUND CONTROLLER
// -------------------------------------------------------------
let currentPredictionResult = null;

function initPlayground() {
  const input = document.getElementById('testInput');
  const charCount = document.getElementById('charCount');
  const btnPredict = document.getElementById('btnPredict');
  const btnClear = document.getElementById('btnClear');

  input.addEventListener('input', () => {
    charCount.textContent = `${input.value.length} ký tự`;
    if (input.value.trim().length === 0) {
      const emptyState = document.getElementById('playgroundEmptyState');
      if (emptyState) emptyState.style.display = 'flex';
      const box = document.getElementById('predictionBox');
      if (box) box.style.display = 'none';
    }
  });

  input.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key === 'Enter') {
      e.preventDefault();
      triggerMainPredict();
    }
  });

  const chips = document.querySelectorAll('.chip-item');
  chips.forEach(chip => {
    chip.addEventListener('click', () => {
      const sample = chip.getAttribute('data-sample');
      input.value = sample;
      charCount.textContent = `${sample.length} ký tự`;
      triggerMainPredict();
    });
  });

  btnPredict.addEventListener('click', triggerMainPredict);

  btnClear.addEventListener('click', () => {
    input.value = '';
    charCount.textContent = '0 ký tự';
    const emptyState = document.getElementById('playgroundEmptyState');
    if (emptyState) emptyState.style.display = 'flex';
    const box = document.getElementById('predictionBox');
    if (box) box.style.display = 'none';
    input.focus();
  });

  // Toggle View Buttons (Tô đậm vi phạm vs Bản đã che từ nhạy cảm)
  const btnHighlight = document.getElementById('btnViewHighlight');
  const btnCensored = document.getElementById('btnViewCensored');
  const hlBody = document.getElementById('predHighlightBody');
  const htLabel = document.getElementById('htBoxLabel');

  if (btnHighlight && btnCensored) {
    btnHighlight.addEventListener('click', () => {
      btnHighlight.classList.add('active');
      btnCensored.classList.remove('active');
      if (currentPredictionResult) {
        const inputText = document.getElementById('testInput').value.trim();
        if (htLabel) htLabel.textContent = '🔍 Văn bản với từ khóa vi phạm được tô đậm:';
        hlBody.innerHTML = buildHighlightedHTML(
          inputText,
          currentPredictionResult.detected_keywords,
          currentPredictionResult.label,
          currentPredictionResult.probabilities
        );
      }
    });

    btnCensored.addEventListener('click', () => {
      btnCensored.classList.add('active');
      btnHighlight.classList.remove('active');
      if (currentPredictionResult) {
        if (htLabel) htLabel.textContent = '✨ Văn bản sau khi biên tập / che từ vi phạm (Censored View):';
        hlBody.textContent = currentPredictionResult.censored_text || '';
      }
    });
  }
}

function triggerMainPredict() {
  const text = document.getElementById('testInput').value.trim();
  if (!text) {
    showToast('Vui lòng nhập nội dung để phân loại.', 'info');
    return;
  }
  runPrediction(text);
}

function runPrediction(text) {
  const btnPredict = document.getElementById('btnPredict');
  btnPredict.disabled = true;
  btnPredict.innerHTML = '<span class="btn-icon">⏳</span><span>Đang phân tích học sâu...</span>';

  fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: text, source: 'Web' })
  })
    .then(r => r.json())
    .then(res => {
      renderPredictionResult(res);
      showToast(`PhoBERT-v4: ${res.label_vn}`, res.label === 'CLEAN' ? 'success' : 'danger');
    })
    .catch(err => {
      console.error(err);
      showToast('Lỗi khi phân loại câu', 'danger');
    })
    .finally(() => {
      btnPredict.disabled = false;
      btnPredict.innerHTML = '<span class="btn-icon">⚡</span><span>Phân Loại Với PhoBERT-v4</span>';
    });
}

function renderPredictionResult(res) {
  const emptyState = document.getElementById('playgroundEmptyState');
  if (emptyState) emptyState.style.display = 'none';
  const box = document.getElementById('predictionBox');
  box.style.display = 'block';
  const badge = document.getElementById('predBadge');
  const conf = document.getElementById('predConfidence');
  const subnote = document.getElementById('predSubnote');
  const notes = document.getElementById('predNotes');

  box.classList.remove('result-CLEAN', 'result-OFFENSIVE', 'result-HATE');
  badge.classList.remove('badge-CLEAN', 'badge-OFFENSIVE', 'badge-HATE');

  box.classList.add(`result-${res.label}`);
  badge.classList.add(`badge-${res.label}`);
  badge.textContent = res.label_vn;
  conf.textContent = `${res.confidence}%`;

  if (res.label === 'HATE') {
    subnote.textContent = 'Mức độ cảnh báo: Nghiêm trọng (Thù ghét)';
  } else if (res.label === 'OFFENSIVE') {
    subnote.textContent = 'Mức độ cảnh báo: Cảnh báo (Xúc phạm, thô tục)';
  } else {
    subnote.textContent = 'Mức độ cảnh báo: An toàn (CLEAN)';
  }

  // Radial Gauge
  updateRadialGauge(res.confidence, res.label);

  // Dynamic 3D Reaction Sticker Update
  const banner = document.getElementById('stickerBanner');
  const stickerImg = document.getElementById('resStickerImg');
  const statusTag = document.getElementById('stkStatusTag');
  const statusDesc = document.getElementById('stkStatusDesc');

  if (banner && stickerImg && statusTag && statusDesc) {
    if (res.label === 'CLEAN') {
      stickerImg.src = '/static/img/stickers/clean_shield.png';
      statusTag.textContent = '🛡️ NỘI DUNG AN TOÀN (CLEAN)';
      statusTag.style.color = '#00ff9d';
      statusDesc.textContent = 'Bình luận lành mạnh, tích cực hoặc giao tiếp đời thường. Hoàn toàn đạt chuẩn văn hóa!';
      banner.style.borderColor = '#00ff9d';
      banner.style.boxShadow = '0 8px 30px rgba(0, 255, 157, 0.4)';
      stickerImg.style.filter = 'drop-shadow(0 6px 16px rgba(0, 255, 157, 0.6))';
    } else if (res.label === 'OFFENSIVE') {
      stickerImg.src = '/static/img/stickers/hate_alert.png';
      statusTag.textContent = '🟡 CẢNH BÁO: XÚC PHẠM (OFFENSIVE)';
      statusTag.style.color = '#ffe600';
      statusDesc.textContent = 'Phát hiện lời lẽ thô tục, chửi thề hoặc lăng mạ người khác. Cần dán nhãn cảnh cáo!';
      banner.style.borderColor = '#ffe600';
      banner.style.boxShadow = '0 8px 30px rgba(255, 230, 0, 0.4)';
      stickerImg.style.filter = 'drop-shadow(0 6px 16px rgba(255, 230, 0, 0.6))';
    } else {
      stickerImg.src = '/static/img/stickers/hate_alert.png';
      statusTag.textContent = '🚨 BÁO ĐỘNG ĐỎ: THÙ GHÉT (HATE SPEECH)';
      statusTag.style.color = '#ff2a5f';
      statusDesc.textContent = 'Phát hiện nội dung thù ghét độc hại, kích động thù hằn, phân biệt vùng miền nghiêm trọng!';
      banner.style.borderColor = '#ff2a5f';
      banner.style.boxShadow = '0 8px 30px rgba(255, 42, 95, 0.5)';
      stickerImg.style.filter = 'drop-shadow(0 6px 16px rgba(255, 42, 95, 0.7))';
    }
  }

  // Bars
  const p = res.probabilities;
  document.getElementById('probValClean').textContent = `${p.CLEAN}%`;
  document.getElementById('probValOffensive').textContent = `${p.OFFENSIVE}%`;
  document.getElementById('probValHate').textContent = `${p.HATE}%`;

  document.getElementById('barClean').style.width = `${p.CLEAN}%`;
  document.getElementById('barOffensive').style.width = `${p.OFFENSIVE}%`;
  document.getElementById('barHate').style.width = `${p.HATE}%`;

  // Keywords
  const kwBox = document.getElementById('kwBox');
  const kwChips = document.getElementById('kwChips');
  kwChips.innerHTML = '';
  if (res.detected_keywords && res.detected_keywords.length > 0) {
    res.detected_keywords.forEach(kw => {
      const chip = document.createElement('span');
      chip.className = 'tag-chip';
      chip.textContent = kw;
      kwChips.appendChild(chip);
    });
    kwBox.style.display = 'block';
  } else {
    kwBox.style.display = 'none';
  }

  currentPredictionResult = res;

  // Render Contextual Intelligence Card
  const cicCard = document.getElementById('contextIntelCard');
  if (cicCard && res.context_details) {
    const cd = res.context_details;
    const topicBadge = document.getElementById('cicTopicBadge');
    const macroCtx = document.getElementById('cicMacroContext');
    const healthyCov = document.getElementById('cicHealthyCoverage');
    const violDensity = document.getElementById('cicViolationDensity');
    const ctxType = document.getElementById('cicContextType');
    const recText = document.getElementById('cicRecommendation');

    if (topicBadge) {
      topicBadge.textContent = cd.topic || 'Chủ đề';
      topicBadge.classList.remove('badge-danger', 'badge-warning');
      if (res.label === 'HATE') topicBadge.classList.add('badge-danger');
      else if (res.label === 'OFFENSIVE') topicBadge.classList.add('badge-warning');
    }

    if (macroCtx) {
      macroCtx.textContent = cd.macro_context || (res.label === 'CLEAN' ? 'Chuẩn mực' : 'Tiêu cực / Công kích');
      macroCtx.classList.remove('cic-good', 'cic-danger');
      if (res.label === 'CLEAN') macroCtx.classList.add('cic-good');
      else macroCtx.classList.add('cic-danger');
    }

    if (healthyCov) {
      healthyCov.textContent = `${cd.healthy_coverage}%`;
      healthyCov.classList.remove('cic-good', 'cic-warning', 'cic-danger');
      if (cd.healthy_coverage >= 70) healthyCov.classList.add('cic-good');
      else if (cd.healthy_coverage >= 30) healthyCov.classList.add('cic-warning');
      else healthyCov.classList.add('cic-danger');
    }

    if (violDensity) {
      const vCountStr = cd.violation_count > 0 ? `${cd.violation_count} từ` : (res.label === 'CLEAN' ? '0 từ' : 'Ngữ nghĩa PhoBERT');
      violDensity.textContent = `${cd.violation_density}% (${vCountStr})`;
      violDensity.classList.remove('cic-good', 'cic-warning', 'cic-danger');
      if (cd.violation_density > 50) violDensity.classList.add('cic-danger');
      else if (cd.violation_density > 0) violDensity.classList.add('cic-warning');
      else violDensity.classList.add('cic-good');
    }

    if (ctxType) {
      ctxType.classList.remove('cic-good', 'cic-warning', 'cic-danger');
      if (res.label === 'HATE') {
        ctxType.textContent = 'Thù ghét, công kích độc hại';
        ctxType.classList.add('cic-danger');
      } else if (res.label === 'OFFENSIVE') {
        if (cd.context_type === 'LOCAL_PROFANITY_IN_HEALTHY_CONTEXT') {
          ctxType.textContent = 'Vi phạm cá biệt, không đại diện toàn bài';
          ctxType.classList.add('cic-warning');
        } else {
          ctxType.textContent = 'Xúc phạm, vi phạm tiêu chuẩn';
          ctxType.classList.add('cic-danger');
        }
      } else {
        ctxType.textContent = 'Chuẩn mực, an toàn';
        ctxType.classList.add('cic-good');
      }
    }

    const recBox = document.querySelector('.cic-recommendation-box');
    if (recBox) {
      recBox.classList.remove('cic-rec-danger', 'cic-rec-warning');
      if (res.label === 'HATE') recBox.classList.add('cic-rec-danger');
      else if (res.label === 'OFFENSIVE') recBox.classList.add('cic-rec-warning');
    }

    if (recText) recText.textContent = cd.recommendation || '';
    cicCard.style.display = 'block';

    // Reset toggle view buttons state
    const btnHighlight = document.getElementById('btnViewHighlight');
    const btnCensored = document.getElementById('btnViewCensored');
    if (btnHighlight && btnCensored) {
      btnHighlight.classList.add('active');
      btnCensored.classList.remove('active');
    }
  } else if (cicCard) {
    cicCard.style.display = 'none';
  }

  // Highlighted Text with Inline Keywords
  const hlBox = document.getElementById('predHighlightBox');
  const hlBody = document.getElementById('predHighlightBody');
  const htLabel = document.getElementById('htBoxLabel');
  const inputText = document.getElementById('testInput').value.trim();

  if (htLabel) htLabel.textContent = '🔍 Văn bản với từ khóa vi phạm được tô đậm:';

  if (res.detected_keywords && res.detected_keywords.length > 0 && inputText) {
    hlBody.innerHTML = buildHighlightedHTML(inputText, res.detected_keywords, res.label, res.probabilities);
    hlBox.style.display = 'block';
  } else {
    hlBox.style.display = 'none';
  }

  // Notes
  notes.textContent = res.analysis || '';

  // Render Segment Breakdown Card if multiple segments exist
  renderSegmentBreakdownUI(
    'segmentBreakdownCard',
    'sbcBadgeCount',
    'sbcPillClean',
    'sbcPillToxic',
    'sbcList',
    res.segments_data
  );
}

// -------------------------------------------------------------
// 6. TAB 2: IMAGE OCR CONTROLLER
// -------------------------------------------------------------
let selectedOcrFile = null;
let selectedOcrFileType = 'image'; // 'image' or 'document'

function initOcrEngine() {
  const dropzone = document.getElementById('ocrDropzone');
  const fileInput = document.getElementById('ocrFileInput');
  const dropzoneContent = document.getElementById('dropzoneContent');
  const previewWrapper = document.getElementById('previewWrapper');
  const imgPreview = document.getElementById('ocrImagePreview');
  const btnRemoveImg = document.getElementById('btnRemoveImg');
  const docPreviewWrapper = document.getElementById('docPreviewWrapper');
  const btnRemoveDoc = document.getElementById('btnRemoveDoc');
  const btnRunOcr = document.getElementById('btnRunOcr');
  const btnPasteClipboard = document.getElementById('btnPasteClipboard');
  const btnCopyOcr = document.getElementById('btnCopyOcr');
  const btnSendToPlayground = document.getElementById('btnSendToPlayground');
  const laserScanner = document.getElementById('laserScanner');

  const DOC_EXTENSIONS = ['.pdf', '.docx', '.doc'];

  function isDocumentFile(file) {
    const name = (file.name || '').toLowerCase();
    return DOC_EXTENSIONS.some(ext => name.endsWith(ext));
  }

  function getDocIcon(filename) {
    const name = (filename || '').toLowerCase();
    if (name.endsWith('.pdf')) return '📕';
    if (name.endsWith('.docx') || name.endsWith('.doc')) return '📘';
    return '📄';
  }

  function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  }

  function clearSelection() {
    selectedOcrFile = null;
    selectedOcrFileType = 'image';
    fileInput.value = '';
    previewWrapper.style.display = 'none';
    if (docPreviewWrapper) docPreviewWrapper.style.display = 'none';
    dropzoneContent.style.display = 'block';
    btnRunOcr.disabled = true;
  }

  function handleSelectedFile(file) {
    if (isDocumentFile(file)) {
      selectedOcrFile = file;
      selectedOcrFileType = 'document';
      dropzoneContent.style.display = 'none';
      previewWrapper.style.display = 'none';
      if (docPreviewWrapper) {
        docPreviewWrapper.style.display = 'block';
        const iconEl = document.getElementById('docPreviewIcon');
        const nameEl = document.getElementById('docPreviewName');
        const sizeEl = document.getElementById('docPreviewSize');
        if (iconEl) iconEl.textContent = getDocIcon(file.name);
        if (nameEl) nameEl.textContent = file.name;
        if (sizeEl) sizeEl.textContent = formatFileSize(file.size);
      }
      btnRunOcr.disabled = false;
      showToast(`Đã chọn tệp: ${file.name}`, 'success');
    } else if (file.type && file.type.startsWith('image/')) {
      selectedOcrFile = file;
      selectedOcrFileType = 'image';
      if (docPreviewWrapper) docPreviewWrapper.style.display = 'none';
      const reader = new FileReader();
      reader.onload = (e) => {
        imgPreview.src = e.target.result;
        dropzoneContent.style.display = 'none';
        previewWrapper.style.display = 'inline-block';
        btnRunOcr.disabled = false;
      };
      reader.readAsDataURL(file);
    } else {
      showToast('Định dạng không hỗ trợ! Vui lòng chọn ảnh (PNG, JPG), PDF hoặc Word (.docx).', 'danger');
    }
  }

  dropzone.addEventListener('click', (e) => {
    if (e.target !== btnRemoveImg && e.target !== btnRemoveDoc) fileInput.click();
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleSelectedFile(e.target.files[0]);
    }
  });

  ['dragenter', 'dragover'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
    });
  });

  dropzone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    if (dt.files && dt.files[0]) {
      handleSelectedFile(dt.files[0]);
    }
  });

  window.addEventListener('paste', (e) => {
    const items = (e.clipboardData || e.originalEvent.clipboardData).items;
    for (let index in items) {
      const item = items[index];
      if (item.kind === 'file' && item.type.startsWith('image/')) {
        const blob = item.getAsFile();
        handleSelectedFile(blob);
        showToast('Đã dán ảnh từ clipboard!', 'success');
        break;
      }
    }
  });

  btnPasteClipboard.addEventListener('click', async () => {
    try {
      const clipboardItems = await navigator.clipboard.read();
      for (const clipboardItem of clipboardItems) {
        for (const type of clipboardItem.types) {
          if (type.startsWith('image/')) {
            const blob = await clipboardItem.getType(type);
            handleSelectedFile(blob);
            showToast('Đã dán ảnh thành công!', 'success');
            return;
          }
        }
      }
      showToast('Không tìm thấy ảnh trong clipboard (Hãy thử Ctrl + V).', 'info');
    } catch (err) {
      showToast('Hãy nhấn trực tiếp Ctrl + V để dán ảnh chụp màn hình!', 'info');
    }
  });

  btnRemoveImg.addEventListener('click', (e) => {
    e.stopPropagation();
    clearSelection();
  });

  if (btnRemoveDoc) {
    btnRemoveDoc.addEventListener('click', (e) => {
      e.stopPropagation();
      clearSelection();
    });
  }

  btnRunOcr.addEventListener('click', () => {
    if (!selectedOcrFile) return;

    btnRunOcr.disabled = true;
    laserScanner.style.display = 'block';

    if (selectedOcrFileType === 'document') {
      // PDF / Word document upload
      btnRunOcr.innerHTML = '<span class="btn-icon">⏳</span><span>Đang trích xuất văn bản từ tệp...</span>';
      const formData = new FormData();
      formData.append('file', selectedOcrFile);

      fetch('/api/upload_document', {
        method: 'POST',
        body: formData
      })
        .then(r => r.json())
        .then(res => {
          if (!res.success) {
            showToast(res.error || 'Không trích xuất được văn bản từ tệp', 'danger');
            return;
          }
          const ocrText = res.ocr.text;
          document.getElementById('ocrExtractedText').value = ocrText;
          renderOcrPrediction(res.prediction);
          const pages = res.ocr.pages || 0;
          const pagesInfo = pages > 0 ? ` (${pages} trang)` : '';
          showToast(`Đã trích xuất văn bản${pagesInfo} và phân loại thành công!`, 'success');
        })
        .catch(err => {
          console.error(err);
          showToast('Lỗi khi xử lý tệp tài liệu', 'danger');
        })
        .finally(() => {
          btnRunOcr.disabled = false;
          btnRunOcr.innerHTML = '<span class="btn-icon">🔍</span><span>Trích Xuất Chữ & Phân Loại Ngay</span>';
          laserScanner.style.display = 'none';
        });
    } else {
      // Image OCR
      btnRunOcr.innerHTML = '<span class="btn-icon">⏳</span><span>Đang quét Tesseract OCR tiếng Việt...</span>';
      const formData = new FormData();
      formData.append('image', selectedOcrFile);

      fetch('/api/ocr', {
        method: 'POST',
        body: formData
      })
        .then(r => r.json())
        .then(res => {
          if (!res.success) {
            showToast(res.error || 'Không nhận diện được chữ trong ảnh', 'danger');
            return;
          }
          const ocrText = res.ocr.text;
          document.getElementById('ocrExtractedText').value = ocrText;
          renderOcrPrediction(res.prediction);
          showToast('Đã bóc tách chữ và phân loại thành công!', 'success');
        })
        .catch(err => {
          console.error(err);
          showToast('Lỗi khi chạy OCR ảnh', 'danger');
        })
        .finally(() => {
          btnRunOcr.disabled = false;
          btnRunOcr.innerHTML = '<span class="btn-icon">🔍</span><span>Trích Xuất Chữ & Phân Loại Ngay</span>';
          laserScanner.style.display = 'none';
        });
    }
  });

  btnCopyOcr.addEventListener('click', () => {
    const text = document.getElementById('ocrExtractedText').value;
    if (text) {
      navigator.clipboard.writeText(text);
      showToast('Đã sao chép văn bản vào bộ nhớ tạm!', 'success');
    }
  });

  btnSendToPlayground.addEventListener('click', () => {
    const text = document.getElementById('ocrExtractedText').value.trim();
    if (text) {
      document.getElementById('testInput').value = text;
      document.getElementById('charCount').textContent = `${text.length} ký tự`;
      document.querySelector('.nav-tab[data-tab="tab-text"]').click();
      triggerMainPredict();
    }
  });
}

function renderOcrPrediction(pred) {
  const box = document.getElementById('ocrPredBox');
  const badge = document.getElementById('ocrPredBadge');
  const conf = document.getElementById('ocrPredConfidence');

  box.style.display = 'block';
  box.classList.remove('result-CLEAN', 'result-OFFENSIVE', 'result-HATE');
  badge.classList.remove('badge-CLEAN', 'badge-OFFENSIVE', 'badge-HATE');

  box.classList.add(`result-${pred.label}`);
  badge.classList.add(`badge-${pred.label}`);
  badge.textContent = pred.label_vn;
  conf.textContent = `${pred.confidence}%`;

  const p = pred.probabilities;
  document.getElementById('ocrProbClean').textContent = `${p.CLEAN}%`;
  document.getElementById('ocrProbOffensive').textContent = `${p.OFFENSIVE}%`;
  document.getElementById('ocrProbHate').textContent = `${p.HATE}%`;

  document.getElementById('ocrBarClean').style.width = `${p.CLEAN}%`;
  document.getElementById('ocrBarOffensive').style.width = `${p.OFFENSIVE}%`;
  document.getElementById('ocrBarHate').style.width = `${p.HATE}%`;

  const kwBox = document.getElementById('ocrKwBox');
  const kwChips = document.getElementById('ocrKwChips');
  kwChips.innerHTML = '';
  if (pred.detected_keywords && pred.detected_keywords.length > 0) {
    pred.detected_keywords.forEach(kw => {
      const chip = document.createElement('span');
      chip.className = 'tag-chip';
      chip.textContent = kw;
      kwChips.appendChild(chip);
    });
    kwBox.style.display = 'block';
  } else {
    kwBox.style.display = 'none';
  }

  // Highlighted OCR Text with Inline Keywords
  const hlBox = document.getElementById('ocrHighlightBox');
  const hlBody = document.getElementById('ocrHighlightBody');
  const ocrText = document.getElementById('ocrExtractedText').value.trim();
  if (pred.detected_keywords && pred.detected_keywords.length > 0 && ocrText) {
    hlBody.innerHTML = buildHighlightedHTML(ocrText, pred.detected_keywords, pred.label, pred.probabilities);
    hlBox.style.display = 'block';
  } else {
    hlBox.style.display = 'none';
  }

  // Render Segment Breakdown Card for OCR if multiple segments exist
  renderSegmentBreakdownUI(
    'ocrSegmentBreakdownCard',
    'ocrSbcBadgeCount',
    'ocrSbcPillClean',
    'ocrSbcPillToxic',
    'ocrSbcList',
    pred.segments_data
  );
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function renderSegmentBreakdownUI(containerId, countBadgeId, pillCleanId, pillToxicId, listId, segmentsData) {
  const card = document.getElementById(containerId);
  if (!card) return;

  if (segmentsData && segmentsData.segments && segmentsData.segments.length > 0) {
    const badgeCount = document.getElementById(countBadgeId);
    const pillClean = document.getElementById(pillCleanId);
    const pillToxic = document.getElementById(pillToxicId);
    const list = document.getElementById(listId);

    const totalSegs = segmentsData.total_segments || segmentsData.segments.length;
    const cleanCnt = segmentsData.clean_count !== undefined ? segmentsData.clean_count : segmentsData.segments.filter(s => s.label === 'CLEAN').length;
    const toxicCnt = segmentsData.offensive_count !== undefined && segmentsData.hate_count !== undefined 
      ? (segmentsData.offensive_count + segmentsData.hate_count) 
      : segmentsData.segments.filter(s => s.label !== 'CLEAN').length;
    const cleanPct = segmentsData.clean_percent !== undefined ? segmentsData.clean_percent : Math.round((cleanCnt / totalSegs) * 100);
    const toxicPct = segmentsData.toxic_percent !== undefined ? segmentsData.toxic_percent : Math.round((toxicCnt / totalSegs) * 100);

    if (badgeCount) badgeCount.textContent = `${totalSegs} phân đoạn`;
    if (pillClean) pillClean.textContent = `🟢 ${cleanCnt} An toàn (${cleanPct}%)`;
    if (pillToxic) pillToxic.textContent = `🟡 ${toxicCnt} Vi phạm (${toxicPct}%)`;

    if (list) {
      list.innerHTML = '';
      segmentsData.segments.forEach(seg => {
        const item = document.createElement('div');
        const itemClass = seg.label === 'HATE' ? 'item-hate' : (seg.label === 'OFFENSIVE' ? 'item-offensive' : 'item-clean');
        const badgeClass = seg.label === 'HATE' ? 'sbc-badge-hate' : (seg.label === 'OFFENSIVE' ? 'sbc-badge-offensive' : 'sbc-badge-clean');
        const badgeIcon = seg.label === 'HATE' ? '🔴 THÙ GHÉT' : (seg.label === 'OFFENSIVE' ? '🟡 XÚC PHẠM' : '🟢 AN TOÀN');

        item.className = `sbc-item ${itemClass}`;

        let kwHtml = '';
        if (seg.detected_keywords && seg.detected_keywords.length > 0) {
          const impacts = seg.keyword_impacts || {};
          const chips = seg.detected_keywords.map(k => {
            const impVal = impacts[k];
            const impStr = (impVal !== undefined && impVal !== null) ? ` <strong>(-${impVal}%)</strong>` : '';
            return `<span class="sbc-kw-chip">⚠️ <strong>${escapeHtml(k)}</strong>${impStr}</span>`;
          }).join(' ');
          kwHtml = `<div class="sbc-item-kw"><span>🔍 Từ độc hại phát hiện & % ảnh hưởng:</span> ${chips}</div>`;
        }

        let probsInfo = '';
        if (seg.probabilities) {
          probsInfo = `<span style="font-size:0.75rem; color:#94a3b8; margin-left:8px;">(An toàn: ${seg.probabilities.CLEAN || 0}%, Xúc phạm: ${seg.probabilities.OFFENSIVE || 0}%, Thù ghét: ${seg.probabilities.HATE || 0}%)</span>`;
        }

        let censoredHtml = '';
        if (seg.censored_text && seg.censored_text !== seg.text && seg.detected_keywords && seg.detected_keywords.length > 0) {
          censoredHtml = `<div style="font-size:0.8rem; color:#94a3b8; margin-top:4px;">✂️ <em>Bản che từ:</em> "${escapeHtml(seg.censored_text)}"</div>`;
        }

        item.innerHTML = `
          <div class="sbc-item-head">
            <span class="sbc-item-title">📌 ${escapeHtml(seg.title)}</span>
            <div style="display:flex; align-items:center; gap:6px;">
              ${probsInfo}
              <span class="sbc-item-badge ${badgeClass}">${badgeIcon} • ${seg.confidence}%</span>
            </div>
          </div>
          <div class="sbc-item-text">"${escapeHtml(seg.text)}"</div>
          ${censoredHtml}
          <div class="sbc-item-footer">
            ${kwHtml}
            <div class="sbc-item-rec">💡 ${escapeHtml(seg.recommendation || '')}</div>
          </div>
        `;
        list.appendChild(item);
      });
    }
    card.style.display = 'block';
  } else {
    card.style.display = 'none';
  }
}

// Global reference for Screen OCR text transfer
let currentScreenText = '';

function renderScreenPrediction(pred, ocrText) {
  currentScreenText = ocrText || '';

  const emptyState = document.getElementById('screenEmptyState');
  if (emptyState) emptyState.style.display = 'none';

  const box = document.getElementById('screenPredBox');
  if (!box) return;
  box.style.display = 'block';

  const badge = document.getElementById('screenPredBadge');
  const conf = document.getElementById('screenPredConfidence');

  box.classList.remove('result-CLEAN', 'result-OFFENSIVE', 'result-HATE');
  badge.classList.remove('badge-CLEAN', 'badge-OFFENSIVE', 'badge-HATE');

  box.classList.add(`result-${pred.label}`);
  badge.classList.add(`badge-${pred.label}`);
  badge.textContent = pred.label_vn;
  conf.textContent = `${pred.confidence}%`;

  // Dynamic 3D Reaction Sticker Banner for Screen
  const banner = document.getElementById('screenStickerBanner');
  const stickerImg = document.getElementById('screenResStickerImg');
  const statusTag = document.getElementById('screenStkStatusTag');
  const statusDesc = document.getElementById('screenStkStatusDesc');

  if (banner && stickerImg && statusTag && statusDesc) {
    if (pred.label === 'CLEAN') {
      stickerImg.src = '/static/img/stickers/clean_shield.png';
      statusTag.textContent = '🛡️ NỘI DUNG MÀN HÌNH AN TOÀN (CLEAN)';
      statusTag.style.color = '#00ff9d';
      statusDesc.textContent = 'Khung hình đạt chuẩn, không phát hiện ngôn từ độc hại hoặc vi phạm tiêu chuẩn cộng đồng!';
      banner.style.borderColor = '#00ff9d';
      banner.style.boxShadow = '0 8px 30px rgba(0, 255, 157, 0.3)';
    } else if (pred.label === 'OFFENSIVE') {
      stickerImg.src = '/static/img/stickers/hate_alert.png';
      statusTag.textContent = '🟡 CẢNH BÁO MÀN HÌNH: XÚC PHẠM (OFFENSIVE)';
      statusTag.style.color = '#ffe600';
      statusDesc.textContent = 'Phát hiện lời lẽ thô tục, chửi bậy hoặc lăng mạ người khác trên màn hình!';
      banner.style.borderColor = '#ffe600';
      banner.style.boxShadow = '0 8px 30px rgba(255, 230, 0, 0.35)';
    } else {
      stickerImg.src = '/static/img/stickers/hate_alert.png';
      statusTag.textContent = '🚨 BÁO ĐỘNG ĐỎ: THÙ GHÉT TRÊN MÀN HÌNH (HATE SPEECH)';
      statusTag.style.color = '#ff2a5f';
      statusDesc.textContent = 'Phát hiện nội dung thù ghét độc hại, kích động thù hằn hoặc phân biệt vùng miền!';
      banner.style.borderColor = '#ff2a5f';
      banner.style.boxShadow = '0 8px 30px rgba(255, 42, 95, 0.45)';
    }
  }

  // 3 Probability Bars
  const p = pred.probabilities || { CLEAN: 0, OFFENSIVE: 0, HATE: 0 };
  const pClean = document.getElementById('screenProbClean');
  const pOffensive = document.getElementById('screenProbOffensive');
  const pHate = document.getElementById('screenProbHate');
  if (pClean) pClean.textContent = `${p.CLEAN}%`;
  if (pOffensive) pOffensive.textContent = `${p.OFFENSIVE}%`;
  if (pHate) pHate.textContent = `${p.HATE}%`;

  const bClean = document.getElementById('screenBarClean');
  const bOffensive = document.getElementById('screenBarOffensive');
  const bHate = document.getElementById('screenBarHate');
  if (bClean) bClean.style.width = `${p.CLEAN}%`;
  if (bOffensive) bOffensive.style.width = `${p.OFFENSIVE}%`;
  if (bHate) bHate.style.width = `${p.HATE}%`;

  // Keywords detected panel with % impact
  const kwBox = document.getElementById('screenKwBox');
  const kwChips = document.getElementById('screenKwChips');
  if (kwChips) {
    kwChips.innerHTML = '';
    if (pred.detected_keywords && pred.detected_keywords.length > 0) {
      const toxicTotal = Math.round(((p.OFFENSIVE || 0) + (p.HATE || 0)) * 10) / 10;
      const perKw = Math.round((toxicTotal / Math.max(1, pred.detected_keywords.length)) * 10) / 10;

      pred.detected_keywords.forEach(kw => {
        const chip = document.createElement('span');
        chip.className = 'tag-chip';
        chip.innerHTML = `⚠️ <strong>${escapeHtml(kw)}</strong> <small style="opacity:0.85; margin-left:3px;">(-${perKw}%)</small>`;
        kwChips.appendChild(chip);
      });
      if (kwBox) kwBox.style.display = 'block';
    } else {
      if (kwBox) kwBox.style.display = 'none';
    }
  }

  // Highlighted Screen OCR Text with Inline Keywords & % Impact
  const hlBox = document.getElementById('screenHighlightBox');
  const hlBody = document.getElementById('screenHighlightBody');
  if (hlBox && hlBody) {
    if (pred.detected_keywords && pred.detected_keywords.length > 0 && ocrText) {
      hlBody.innerHTML = buildHighlightedHTML(ocrText, pred.detected_keywords, pred.label, pred.probabilities);
      hlBox.style.display = 'block';
    } else {
      hlBox.style.display = 'none';
    }
  }

  // Segment Breakdown Card for Screen
  renderSegmentBreakdownUI(
    'screenSegmentBreakdownCard',
    'screenSbcBadgeCount',
    'screenSbcPillClean',
    'screenSbcPillToxic',
    'screenSbcList',
    pred.segments_data
  );
}

// -------------------------------------------------------------
// 7. TAB 3: LIVE SCREEN CAPTURE CONTROLLER
// -------------------------------------------------------------
let screenStream = null;
let autoScanInterval = null;

function initScreenCapture() {
  const btnStart = document.getElementById('btnStartScreen');
  if (!btnStart) return;
  const btnCapture = document.getElementById('btnCaptureFrame');
  const btnStop = document.getElementById('btnStopScreen');
  const video = document.getElementById('screenVideo');
  const placeholder = document.getElementById('screenPlaceholder');
  const controls = document.getElementById('screenControls');
  const autoScanToggle = document.getElementById('autoScanToggle');
  const autoScanBadge = document.getElementById('autoScanBadge');
  const manualCaptureBar = document.getElementById('manualCaptureBar');
  const btnManualCapture = document.getElementById('btnManualCapture');

  btnStart.addEventListener('click', async () => {
    try {
      screenStream = await navigator.mediaDevices.getDisplayMedia({
        video: { cursor: 'always' },
        audio: false
      });
      video.srcObject = screenStream;
      video.style.display = 'block';
      placeholder.style.display = 'none';
      controls.style.display = 'flex';
      manualCaptureBar.style.display = 'flex';
      btnManualCapture.disabled = false;

      screenStream.getVideoTracks()[0].addEventListener('ended', stopScreenCapture);
      showToast('Đã kết nối luồng chia sẻ màn hình thành công!', 'success');
    } catch (err) {
      console.error(err);
      showToast('Không thể chia sẻ màn hình: ' + (err.message || 'Đã hủy'), 'danger');
    }
  });

  btnStop.addEventListener('click', stopScreenCapture);

  btnCapture.addEventListener('click', () => {
    captureAndScanFrame();
  });

  const autoScanSelect = document.getElementById('autoScanIntervalSelect');

  function startAutoScanTimer() {
    if (autoScanInterval) clearInterval(autoScanInterval);
    const intervalMs = parseInt(autoScanSelect?.value || '3000', 10);
    captureAndScanFrame();
    autoScanInterval = setInterval(() => {
      captureAndScanFrame();
    }, intervalMs);
  }

  // Request browser desktop notification permission when starting screen share
  btnStart.addEventListener('click', async () => {
    if ('Notification' in window && Notification.permission === 'default') {
      Notification.requestPermission();
    }
  });

  // Manual capture button (works after switching tabs and coming back)
  btnManualCapture.addEventListener('click', () => {
    if (!screenStream || !video.videoWidth || !video.videoHeight) {
      showToast('Chưa có luồng màn hình đang hoạt động. Hãy bắt đầu chia sẻ trước.', 'info');
      return;
    }
    btnManualCapture.disabled = true;
    btnManualCapture.innerHTML = '⏳ Đang chụp & phân tích...';
    captureAndScanFrame();
    setTimeout(() => {
      btnManualCapture.disabled = false;
      btnManualCapture.innerHTML = '📸 Chụp & Kiểm Tra Ngay';
    }, 1800);
  });

  autoScanToggle.addEventListener('change', () => {
    if (autoScanToggle.checked) {
      autoScanBadge.style.display = 'inline-block';
      startAutoScanTimer();
      const sec = Math.round(parseInt(autoScanSelect?.value || '3000', 10) / 1000);
      showToast(`Đã bật chế độ tự động quét mỗi ${sec}s khi bạn lướt màn hình/tab khác`, 'info');
    } else {
      autoScanBadge.style.display = 'none';
      if (autoScanInterval) clearInterval(autoScanInterval);
    }
  });

  if (autoScanSelect) {
    autoScanSelect.addEventListener('change', () => {
      if (autoScanToggle.checked) {
        startAutoScanTimer();
        const sec = Math.round(parseInt(autoScanSelect.value, 10) / 1000);
        showToast(`Đã chuyển tốc độ tự động quét sang mỗi ${sec}s`, 'info');
      }
    });
  }

  // Phím tắt Alt+C để chụp nhanh khung hình màn hình bất cứ lúc nào
  window.addEventListener('keydown', (e) => {
    if (e.altKey && (e.key === 'c' || e.key === 'C')) {
      if (screenStream && video.videoWidth) {
        e.preventDefault();
        captureAndScanFrame();
        showToast('📸 Đã chụp & quét màn hình nhanh (Alt+C)!', 'info');
      }
    }
  });

  function stopScreenCapture() {
    if (screenStream) {
      screenStream.getTracks().forEach(track => track.stop());
      screenStream = null;
    }
    video.srcObject = null;
    video.style.display = 'none';
    placeholder.style.display = 'flex';
    controls.style.display = 'none';
    manualCaptureBar.style.display = 'none';
    btnManualCapture.disabled = true;
    if (autoScanInterval) clearInterval(autoScanInterval);
    autoScanToggle.checked = false;
    autoScanBadge.style.display = 'none';
  }

  function captureAndScanFrame() {
    if (!video.videoWidth || !video.videoHeight) return;

    const canvas = document.getElementById('screenCanvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const base64Data = canvas.toDataURL('image/jpeg', 0.85);

    fetch('/api/screen_scan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_base64: base64Data })
    })
      .then(r => r.json())
      .then(res => {
        if (!res.has_text) return;

        const pred = res.prediction;
        addScreenLog(res.ocr.text, pred);

        // Render full prediction box and segment breakdown for Screen
        renderScreenPrediction(pred, res.ocr.text);

        // Kích hoạt cảnh báo khi có vi phạm hoặc phát hiện từ khóa nhạy cảm
        if (pred.label !== 'CLEAN' || (pred.detected_keywords && pred.detected_keywords.length > 0)) {
          const kwStr = (pred.detected_keywords || []).join(', ');
          showScreenAlert(
            `🚨 CẢNH BÁO VI PHẠM: ${pred.label_vn}`,
            `Phát hiện từ ngữ độc hại: [ ${kwStr || 'Nội dung phản cảm'} ] (Độ tin cậy: ${pred.confidence}%)`
          );
          showToast(`🚨 Phát hiện từ vi phạm: [ ${kwStr} ] (${pred.label_vn} - ${pred.confidence}%)`, 'danger');

          // Âm thanh cảnh báo
          playWarningBeep();

          // Thông báo Desktop Native của trình duyệt nếu người dùng đang ở tab/cửa sổ khác
          if ('Notification' in window && Notification.permission === 'granted' && document.hidden) {
            new Notification(`🚨 PHÁT HIỆN TỪ NGỮ ĐỘC HẠI (${pred.confidence}%)`, {
              body: `Từ vi phạm: [ ${kwStr} ]\nĐộ tin cậy: ${pred.confidence}%\nNội dung: "${res.ocr.text.substring(0, 80)}..."`,
              icon: '/static/img/stickers/hate_alert.png'
            });
          }

          // Trigger fullscreen violation overlay notification
          showViolationOverlay(pred.label, pred.detected_keywords, pred.confidence);
        }
      })
      .catch(err => console.error('Screen scan error:', err));
  }

  // Chuyển kết quả từ Screen sang Tab 1 Kiểm Tra Trực Tiếp
  const btnScreenSendToPlayground = document.getElementById('btnScreenSendToPlayground');
  if (btnScreenSendToPlayground) {
    btnScreenSendToPlayground.addEventListener('click', () => {
      if (currentScreenText) {
        document.getElementById('testInput').value = currentScreenText;
        document.getElementById('charCount').textContent = `${currentScreenText.length} ký tự`;
        const tabTextBtn = document.querySelector('.nav-tab[data-tab="tab-text"]');
        if (tabTextBtn) tabTextBtn.click();
        triggerMainPredict();
      } else {
        showToast('Chưa có nội dung văn bản từ màn hình!', 'info');
      }
    });
  }

  // Mobile / iPhone Screen Capture Helper (Chế độ dành riêng cho điện thoại)
  const btnMobilePickScreen = document.getElementById('btnMobilePickScreen');
  const mobileScreenInput = document.getElementById('mobileScreenInput');
  if (btnMobilePickScreen && mobileScreenInput) {
    btnMobilePickScreen.addEventListener('click', () => {
      mobileScreenInput.click();
    });

    mobileScreenInput.addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;

      btnMobilePickScreen.disabled = true;
      btnMobilePickScreen.innerHTML = '⏳ Đang quét ảnh màn hình iPhone / điện thoại...';
      showToast('Đang tải ảnh màn hình và phân tích qua PhoBERT SOTA...', 'info');

      const formData = new FormData();
      formData.append('image', file);

      fetch('/api/ocr', {
        method: 'POST',
        body: formData
      })
        .then(r => r.json())
        .then(res => {
          if (!res.success) {
            showToast(res.error || 'Không nhận diện được chữ trong ảnh chụp màn hình!', 'danger');
            return;
          }

          const ocrText = res.ocr.text;
          const pred = res.prediction;

          addScreenLog(ocrText, pred);

          // Render full prediction box and segment breakdown for Screen
          renderScreenPrediction(pred, ocrText);

          // Cảnh báo nếu có nội dung độc hại
          if (pred.label !== 'CLEAN' || (pred.detected_keywords && pred.detected_keywords.length > 0)) {
            const kwStr = (pred.detected_keywords || []).join(', ');
            showScreenAlert(
              `🚨 CẢNH BÁO VI PHẠM: ${pred.label_vn}`,
              `Phát hiện từ ngữ độc hại trong ảnh chụp màn hình: [ ${kwStr || 'Nội dung phản cảm'} ] (Độ tin cậy: ${pred.confidence}%)`
            );
            showToast(`🚨 Phát hiện từ vi phạm: [ ${kwStr} ] (${pred.label_vn} - ${pred.confidence}%)`, 'danger');
            playWarningBeep();
            showViolationOverlay(pred.label, pred.detected_keywords, pred.confidence);
          } else {
            showToast('✅ Màn hình an toàn! Không phát hiện nội dung độc hại.', 'success');
          }
        })
        .catch(err => {
          console.error(err);
          showToast('Lỗi khi tải ảnh chụp màn hình!', 'danger');
        })
        .finally(() => {
          btnMobilePickScreen.disabled = false;
          btnMobilePickScreen.innerHTML = '📸 Chọn Ảnh Chụp Màn Hình iPhone Quét Ngay';
          mobileScreenInput.value = '';
        });
    });
  }
}

function showScreenAlert(title, text) {
  const box = document.getElementById('screenAlertBox');
  const alertTitle = document.getElementById('screenAlertTitle');
  const alertText = document.getElementById('screenAlertText');

  alertTitle.textContent = title;
  alertText.textContent = text.length > 120 ? text.substring(0, 120) + '...' : text;
  box.style.display = 'flex';
}

function addScreenLog(text, pred) {
  const empty = document.getElementById('screenEmptyState');
  const list = document.getElementById('screenLogList');

  if (empty) empty.style.display = 'none';
  list.style.display = 'flex';

  const item = document.createElement('div');
  item.className = 'screen-log-entry';
  const timeStr = new Date().toLocaleTimeString('vi-VN');

  const cleanSnippet = text.replace(/\s+/g, ' ').trim();
  const kwBadge = (pred.detected_keywords && pred.detected_keywords.length > 0) 
    ? `<span style="font-size:0.72rem; color:#f87171; background:rgba(239,68,68,0.18); padding:2px 6px; border-radius:4px; margin-right:4px;">Từ khóa: ${pred.detected_keywords.join(', ')}</span>`
    : '';

  item.innerHTML = `
    <span class="source-badge src-screen">Screen</span>
    <span class="log-text" title="${cleanSnippet}">"${cleanSnippet}"</span>
    ${kwBadge}
    <span class="pred-badge-glow badge-${pred.label}" style="font-size:0.75rem; padding:2px 8px; flex-shrink:0;">${pred.label} (${pred.confidence}%)</span>
    <span style="font-size:0.75rem; color:var(--text-muted); flex-shrink:0;">${timeStr}</span>
  `;

  list.insertBefore(item, list.firstChild);

  const countEl = document.getElementById('screenLogCount');
  if (countEl && list) {
    countEl.textContent = `${list.children.length} khung hình`;
  }
}

// -------------------------------------------------------------
// 8. TAB 4: BATCH PROCESSING CONTROLLER
// -------------------------------------------------------------
let batchFileSelected = null;
let lastBatchData = null;
let currentBatchFilter = 'ALL';

function initBatchProcessing() {
  const btnSelect = document.getElementById('btnSelectBatchFile');
  const fileInput = document.getElementById('batchFileInput');
  const fileNameDisplay = document.getElementById('batchFileName');
  const btnRun = document.getElementById('btnRunBatch');
  const btnLoadSample = document.getElementById('btnLoadSampleBatch');
  const btnExportCsv = document.getElementById('btnExportBatchCsv');
  const btnViewCards = document.getElementById('btnViewCards');
  const btnViewTable = document.getElementById('btnViewTable');

  btnSelect.addEventListener('click', () => fileInput.click());

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      batchFileSelected = e.target.files[0];
      const szKb = (batchFileSelected.size / 1024).toFixed(1);
      fileNameDisplay.textContent = `${batchFileSelected.name} (${szKb} KB)`;
      btnRun.disabled = false;
    }
  });

  // Toggle View: Dạng Ô Thẻ vs Dạng Bảng
  if (btnViewCards && btnViewTable) {
    btnViewCards.addEventListener('click', () => {
      btnViewCards.classList.add('active');
      btnViewTable.classList.remove('active');
      const grid = document.getElementById('batchCellsGrid');
      const tblWrap = document.getElementById('batchTableWrap');
      if (grid) grid.style.display = 'grid';
      if (tblWrap) tblWrap.style.display = 'none';
    });

    btnViewTable.addEventListener('click', () => {
      btnViewTable.classList.add('active');
      btnViewCards.classList.remove('active');
      const grid = document.getElementById('batchCellsGrid');
      const tblWrap = document.getElementById('batchTableWrap');
      if (grid) grid.style.display = 'none';
      if (tblWrap) tblWrap.style.display = 'block';
    });
  }

  // Filter chips in batch
  document.querySelectorAll('.bf-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      document.querySelectorAll('.bf-chip').forEach(c => c.classList.remove('active'));
      chip.classList.add('active');
      currentBatchFilter = chip.getAttribute('data-filter') || 'ALL';
      filterBatchDisplay();
    });
  });

  // Search input in batch
  const batchSearchInput = document.getElementById('batchSearchInput');
  if (batchSearchInput) {
    batchSearchInput.addEventListener('input', () => {
      filterBatchDisplay();
    });
  }

  btnRun.addEventListener('click', () => {
    if (!batchFileSelected) return;

    btnRun.disabled = true;
    btnRun.textContent = '⏳ Đang quét và bóc tách nội dung...';

    const formData = new FormData();
    formData.append('file', batchFileSelected);

    fetch('/api/batch_predict', {
      method: 'POST',
      body: formData
    })
      .then(r => r.json())
      .then(res => {
        if (!res.success) {
          showToast(res.error || 'Lỗi xử lý file', 'danger');
          return;
        }
        renderBatchResults(res);
        showToast(`Đã bóc tách và phân tích xong ${res.total} đoạn văn bản!`, 'success');
      })
      .catch(err => {
        console.error(err);
        showToast('Lỗi khi tải hoặc xử lý file', 'danger');
      })
      .finally(() => {
        btnRun.disabled = false;
        btnRun.textContent = '⚡ Bắt Đầu Quét File';
      });
  });

  btnLoadSample.addEventListener('click', () => {
    const sampleTexts = [
      "Khóa luận của các bạn sinh viên làm rất bài bản và công phu, xin chúc mừng!",
      "Thời tiết hôm nay ở Sài Gòn mát mẻ và dễ chịu thật sự.",
      "Đúng là đồ vô duyên nói chuyện khó nghe vãi",
      "Lũ bắc kỳ ăn rau muống phá hoại đất nước cút hết đi",
      "Đm con chóa occho suk vat mất dạy này tiêu diệt hết đi",
      "Mô hình học sâu này chạy nhanh và kết quả rất ấn tượng!",
      "Thằng này ngu vãi cức, cút xéo khỏi group đi",
      "Bọn mọi rợ ba que đu càng cút về nước đi",
      "Bài viết chia sẻ rất nhiều kiến thức bổ ích, cảm ơn tác giả.",
      "Con đĩ mẹ mày đồ súc vật biến đi cho sạch mắt"
    ];

    btnLoadSample.textContent = '⏳ Đang quét 10 mẫu...';

    fetch('/api/batch_predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ texts: sampleTexts })
    })
      .then(r => r.json())
      .then(res => {
        renderBatchResults(res);
        showToast('Đã nạp và phân loại thành công 10 mẫu dữ liệu thực tế!', 'success');
      })
      .catch(err => console.error(err))
      .finally(() => {
        btnLoadSample.textContent = '🎯 Tải 10 Bình Luận Mẫu Thực Tế';
      });
  });

  btnExportCsv.addEventListener('click', () => {
    if (!lastBatchData || !lastBatchData.results || lastBatchData.results.length === 0) return;
    let csvContent = "data:text/csv;charset=utf-8,\uFEFF";
    csvContent += "STT,Nội Dung Đoạn Văn Bản,Có Độc Hại Không,Tỷ Lệ Độc Hại (%),Nhãn Mô Hình,Độ Tin Cậy (%),Clean (%),Offensive (%),Hate (%),Từ Khóa Vi Phạm\n";

    lastBatchData.results.forEach((item, index) => {
      const idx = item.index !== undefined ? item.index : (index + 1);
      const cleanText = `"${(item.text || '').replace(/"/g, '""')}"`;
      const kw = `"${(item.detected_keywords || []).join('; ')}"`;
      const label = item.label || 'CLEAN';
      const isToxic = (label !== 'CLEAN');
      const p = item.probabilities || { CLEAN: 0, OFFENSIVE: 0, HATE: 0 };
      const toxicPct = item.toxic_percent !== undefined ? item.toxic_percent : (Math.round(((p.OFFENSIVE || 0) + (p.HATE || 0)) * 10) / 10);
      const status = `"${isToxic ? (label === 'HATE' ? 'Có độc hại (Thù ghét)' : 'Có độc hại (Xúc phạm)') : 'An toàn (CLEAN)'}"`;
      csvContent += `${idx},${cleanText},${status},${toxicPct},${label},${item.confidence || 0},${p.CLEAN || 0},${p.OFFENSIVE || 0},${p.HATE || 0},${kw}\n`;
    });

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `kiem_duyet_PhoBERT_${new Date().toISOString().slice(0, 10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  });
}

function renderBatchResults(data) {
  lastBatchData = data;
  const overview = document.getElementById('batchFileOverview');
  const cards = document.getElementById('batchSummaryCards');
  const panel = document.getElementById('batchTablePanel');

  if (overview) overview.style.display = 'flex';
  if (cards) cards.style.display = 'grid';
  if (panel) {
    panel.style.display = 'block';
    // Auto scroll smoothly to the results panel so user sees extracted paragraphs immediately
    setTimeout(() => {
      panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 150);
  }

  // 1. Quét được cái gì nêu ra cái đó (Overview Banner)
  const fileInfo = data.file_info || {};
  const fname = fileInfo.filename || (batchFileSelected ? batchFileSelected.name : 'Tệp văn bản');
  const ftype = fileInfo.file_type || (fname.toLowerCase().endsWith('.docx') ? 'Tài liệu Word (DOCX)' : (fname.toLowerCase().endsWith('.pdf') ? 'Tài liệu PDF' : 'Tài liệu văn bản'));
  const total = data.total || (data.results ? data.results.length : 0);

  // Robust calculation regardless of server structure
  const cleanCount = (data.summary && data.summary.CLEAN) ? data.summary.CLEAN.count : (data.results ? data.results.filter(r => r.label === 'CLEAN').length : 0);
  const offCount = (data.summary && data.summary.OFFENSIVE) ? data.summary.OFFENSIVE.count : (data.results ? data.results.filter(r => r.label === 'OFFENSIVE').length : 0);
  const hateCount = (data.summary && data.summary.HATE) ? data.summary.HATE.count : (data.results ? data.results.filter(r => r.label === 'HATE').length : 0);
  const toxicCount = (offCount + hateCount);
  const cleanPct = total > 0 ? (Math.round((cleanCount / total) * 1000) / 10) : 0;
  const toxicPct = total > 0 ? (Math.round((toxicCount / total) * 1000) / 10) : 0;

  let icon = '📄';
  const fnameLower = fname.toLowerCase();
  if (fnameLower.endsWith('.pdf')) icon = '📕';
  else if (fnameLower.endsWith('.docx') || fnameLower.endsWith('.doc')) icon = '📘';
  else if (fnameLower.endsWith('.csv')) icon = '📊';
  else if (fnameLower.endsWith('.txt')) icon = '📝';

  const iconEl = document.getElementById('batchFileIcon');
  const nameEl = document.getElementById('batchOverviewName');
  const typeEl = document.getElementById('batchOverviewType');
  const metaEl = document.getElementById('batchOverviewMeta');
  const pillCleanEl = document.getElementById('batchPillCleanVal');
  const pillToxicEl = document.getElementById('batchPillToxicVal');

  if (iconEl) iconEl.textContent = icon;
  if (nameEl) nameEl.textContent = fname;
  if (typeEl) typeEl.textContent = ftype;
  if (metaEl) metaEl.textContent = `Đã bóc tách thành công ${total} đoạn văn bản ${fileInfo.pages ? `(${fileInfo.pages} trang)` : ''}`;
  if (pillCleanEl) pillCleanEl.textContent = `${cleanCount} (${cleanPct}%)`;
  if (pillToxicEl) pillToxicEl.textContent = `${toxicCount} (${toxicPct}%)`;

  // 2. 4 Stat cards
  const elTotal = document.getElementById('batchTotalCount');
  const elCleanC = document.getElementById('batchCleanCount');
  const elCleanP = document.getElementById('batchCleanPct');
  const elOffC = document.getElementById('batchOffCount');
  const elOffP = document.getElementById('batchOffPct');
  const elHateC = document.getElementById('batchHateCount');
  const elHateP = document.getElementById('batchHatePct');

  if (elTotal) elTotal.textContent = total;
  if (elCleanC) elCleanC.textContent = `${cleanCount} đoạn`;
  if (elCleanP) elCleanP.textContent = `${cleanPct}%`;
  if (elOffC) elOffC.textContent = `${offCount} đoạn`;
  if (elOffP) elOffP.textContent = `${total > 0 ? (Math.round((offCount / total) * 1000) / 10) : 0}%`;
  if (elHateC) elHateC.textContent = `${hateCount} đoạn`;
  if (elHateP) elHateP.textContent = `${total > 0 ? (Math.round((hateCount / total) * 1000) / 10) : 0}%`;

  // 3. Filter counts
  const fcAll = document.getElementById('bfCountAll');
  const fcToxic = document.getElementById('bfCountToxic');
  const fcHate = document.getElementById('bfCountHate');
  const fcOff = document.getElementById('bfCountOff');
  const fcClean = document.getElementById('bfCountClean');

  if (fcAll) fcAll.textContent = total;
  if (fcToxic) fcToxic.textContent = toxicCount;
  if (fcHate) fcHate.textContent = hateCount;
  if (fcOff) fcOff.textContent = offCount;
  if (fcClean) fcClean.textContent = cleanCount;

  // 4. Render Grid Cells ("mỗi đoạn văn bản là 1 ô") và Table Rows
  filterBatchDisplay();
}

function filterBatchDisplay() {
  if (!lastBatchData || !lastBatchData.results) return;

  const grid = document.getElementById('batchCellsGrid');
  const tbody = document.getElementById('batchTableBody');
  if (!grid || !tbody) return;

  grid.innerHTML = '';
  tbody.innerHTML = '';

  const fname = (lastBatchData.file_info && lastBatchData.file_info.filename) || (batchFileSelected ? batchFileSelected.name : 'tài liệu');
  const total = lastBatchData.total || lastBatchData.results.length;
  const searchKw = (document.getElementById('batchSearchInput')?.value || '').trim().toLowerCase();

  const results = lastBatchData.results.filter((item, idx) => {
    const label = item.label || 'CLEAN';
    const isToxic = (label !== 'CLEAN');

    if (currentBatchFilter === 'TOXIC' && !isToxic) return false;
    if (currentBatchFilter === 'HATE' && label !== 'HATE') return false;
    if (currentBatchFilter === 'OFFENSIVE' && label !== 'OFFENSIVE') return false;
    if (currentBatchFilter === 'CLEAN' && label !== 'CLEAN') return false;

    if (searchKw) {
      const idxStr = String(item.index !== undefined ? item.index : (idx + 1));
      const textLower = (item.text || '').toLowerCase();
      const kwLower = (item.detected_keywords || []).join(' ').toLowerCase();
      if (!textLower.includes(searchKw) && !idxStr.includes(searchKw) && !kwLower.includes(searchKw)) {
        return false;
      }
    }
    return true;
  });

  if (results.length === 0) {
    grid.innerHTML = `<div style="grid-column: 1/-1; text-align: center; padding: 40px; color: var(--text-muted); font-size: 0.95rem; background: rgba(255,255,255,0.02); border-radius: var(--radius-lg); border: 1px dashed rgba(255,255,255,0.1);">
      🔍 Không tìm thấy đoạn văn bản nào phù hợp với bộ lọc "${currentBatchFilter}" ${searchKw ? `và từ khóa "${searchKw}"` : ''}.
    </div>`;
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; padding: 24px; color: var(--text-muted);">Không có dữ liệu khớp bộ lọc.</td></tr>`;
    return;
  }

  results.forEach((item, arrIdx) => {
    const idx = item.index !== undefined ? item.index : (arrIdx + 1);
    const label = item.label || 'CLEAN';
    const labelVn = item.label_vn || (label === 'HATE' ? 'THÙ GHÉT' : (label === 'OFFENSIVE' ? 'XÚC PHẠM' : 'SẠCH'));
    const isToxic = (label !== 'CLEAN');
    const p = item.probabilities || { CLEAN: 0, OFFENSIVE: 0, HATE: 0 };
    const toxicPct = item.toxic_percent !== undefined ? item.toxic_percent : (Math.round(((p.OFFENSIVE || 0) + (p.HATE || 0)) * 10) / 10);
    const text = item.text || '';

    // CSS modifiers
    let cellClass = 'cell-clean';
    let badgeClass = 'bsc-badge-clean';
    let badgeIcon = '🟢';
    let statusText = 'AN TOÀN (CLEAN)';
    let fillClass = 'fill-clean';

    if (label === 'HATE') {
      cellClass = 'cell-hate';
      badgeClass = 'bsc-badge-hate';
      badgeIcon = '🔴';
      statusText = 'CÓ ĐỘC HẠI - THÙ GHÉT';
      fillClass = 'fill-hate';
    } else if (label === 'OFFENSIVE') {
      cellClass = 'cell-offensive';
      badgeClass = 'bsc-badge-offensive';
      badgeIcon = '🟡';
      statusText = 'CÓ ĐỘC HẠI - XÚC PHẠM';
      fillClass = 'fill-offensive';
    }

    // Keywords chips
    let kwHtml = '';
    if (item.detected_keywords && item.detected_keywords.length > 0) {
      const chips = item.detected_keywords.map(k => `<span class="tag-chip" style="background:rgba(244,63,94,0.18); color:#f43f5e; border:1px solid rgba(244,63,94,0.35); font-size:0.75rem; padding:2px 8px; border-radius:12px;">⚠️ ${escapeHtml(k)}</span>`).join(' ');
      kwHtml = `<div class="bsc-kw-row" style="margin-top:6px; font-size:0.8rem;"><span>🔍 Từ ngữ vi phạm:</span> ${chips}</div>`;
    }

    // Censored text
    let censoredHtml = '';
    if (isToxic && item.censored_text && item.censored_text !== text) {
      censoredHtml = `<div class="bsc-censored-box" style="margin-top:6px;">✂️ <strong>Bản che từ độc hại:</strong> "${escapeHtml(item.censored_text)}"</div>`;
    }

    // 1. CREATE GRID CELL (1 Ô)
    const cell = document.createElement('div');
    cell.className = `batch-segment-cell ${cellClass}`;
    cell.innerHTML = `
      <div class="bsc-head">
        <div class="bsc-index">
          <span class="bsc-idx-num">ĐOẠN #${idx} / ${total}</span>
          <span class="bsc-idx-title" title="Trích xuất từ ${escapeHtml(fname)}">📄 ${escapeHtml(fname)}</span>
        </div>
        <div class="bsc-status-badge ${badgeClass}">
          ${badgeIcon} ${statusText}
        </div>
      </div>

      <!-- Mức độ % độc hại -->
      <div class="bsc-toxic-bar-wrap">
        <div class="bsc-tb-top">
          <span class="bsc-tb-label">
            ${isToxic ? '⚠️ <strong>Tỷ lệ độc hại:</strong>' : '🛡️ <strong>Tỷ lệ an toàn:</strong>'}
          </span>
          <span class="bsc-tb-val ${isToxic ? (label === 'HATE' ? 'text-hate' : 'text-offensive') : 'text-clean'}">
            ${isToxic ? `${toxicPct}% ĐỘC HẠI` : `AN TOÀN (0% độc hại)`}
          </span>
        </div>
        <div class="bsc-tb-track">
          <div class="bsc-tb-fill ${fillClass}" style="width: ${isToxic ? Math.max(toxicPct, 10) : 100}%;"></div>
        </div>
        <div class="bsc-prob-chips">
          <span class="chip-prob prob-clean">🟢 An toàn: ${p.CLEAN || 0}%</span>
          <span class="chip-prob prob-off">🟡 Xúc phạm: ${p.OFFENSIVE || 0}%</span>
          <span class="chip-prob prob-hate">🔴 Thù ghét: ${p.HATE || 0}%</span>
        </div>
      </div>

      <!-- Nội dung nguyên văn bóc tách từ file -->
      <div class="bsc-text-box">
        <div class="bsc-text-label">📄 Nội dung nguyên văn bóc tách từ file:</div>
        <div class="bsc-text-content">"${escapeHtml(text)}"</div>
      </div>

      ${censoredHtml}
      ${kwHtml}

      <div class="bsc-rec-box">
        💡 <strong>Đánh giá PhoBERT:</strong> ${escapeHtml(item.recommendation || (isToxic ? 'Nội dung có dấu hiệu xúc phạm/thù ghét, cần lưu ý kiểm duyệt.' : 'Nội dung chuẩn mực văn hóa, phù hợp xuất bản công khai.'))}
      </div>
    `;
    grid.appendChild(cell);

    // 2. CREATE TABLE ROW
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${idx}</td>
      <td style="font-weight:600; max-width:340px; word-break:break-word;">${escapeHtml(text)}</td>
      <td><span class="pred-badge-glow badge-${label}" style="font-size:0.75rem; padding:4px 9px;">${badgeIcon} ${labelVn}</span></td>
      <td><strong class="${isToxic ? 'text-hate' : 'text-clean'}">${isToxic ? `${toxicPct}%` : '0% (An toàn)'}</strong></td>
      <td style="font-size:0.78rem;">
        <span class="text-clean">C: ${p.CLEAN || 0}%</span> | 
        <span class="text-offensive">O: ${p.OFFENSIVE || 0}%</span> | 
        <span class="text-hate">H: ${p.HATE || 0}%</span>
      </td>
      <td>${item.detected_keywords && item.detected_keywords.length > 0 ? item.detected_keywords.map(k => `<span class="tag-chip">${escapeHtml(k)}</span>`).join(' ') : '<span style="color:var(--text-muted);">-</span>'}</td>
    `;
    tbody.appendChild(tr);
  });
}

// -------------------------------------------------------------
// 9. TAB 5: AUDIT HISTORY & STATS CONTROLLER
// -------------------------------------------------------------
function initHistoryAndStats() {
  const btnRefresh = document.getElementById('btnRefreshHistory');
  const btnClear = document.getElementById('btnClearHistory');
  const filterLabel = document.getElementById('filterLabel');
  const filterSource = document.getElementById('filterSource');

  btnRefresh.addEventListener('click', () => {
    loadHistory();
    loadStats();
    showToast('Đã làm mới dữ liệu lịch sử và thống kê!', 'info');
  });

  filterLabel.addEventListener('change', loadHistory);
  filterSource.addEventListener('change', loadHistory);

  btnClear.addEventListener('click', () => {
    if (confirm('Bạn có chắc chắn muốn xóa toàn bộ lịch sử kiểm tra không?')) {
      fetch('/api/history/clear', { method: 'POST' })
        .then(r => r.json())
        .then(res => {
          showToast(res.message, 'success');
          loadHistory();
          loadStats();
        });
    }
  });

  loadStats();
  loadHistory();
}

function loadHistory() {
  const tbody = document.getElementById('historyTableBody');
  const label = document.getElementById('filterLabel').value;
  const source = document.getElementById('filterSource').value;

  let url = '/api/history?limit=100';
  if (label) url += `&label=${label}`;
  if (source) url += `&source=${encodeURIComponent(source)}`;

  fetch(url)
    .then(r => r.json())
    .then(data => {
      const history = data.history || [];
      const countBadge = document.getElementById('historyCountBadge');
      if (countBadge) {
        countBadge.textContent = `${history.length} lượt`;
      }
      tbody.innerHTML = '';

      if (history.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; padding: 24px; color: var(--text-muted);">Chưa có lượt kiểm tra nào phù hợp với bộ lọc.</td></tr>';
        return;
      }

      history.forEach(item => {
        const tr = document.createElement('tr');
        const kwText = item.detected_keywords && item.detected_keywords.length > 0
          ? item.detected_keywords.map(k => `<span class="tag-chip">${k}</span>`).join(' ')
          : '<span style="color:var(--text-muted);">-</span>';

        let srcClass = 'src-web';
        if (item.source.includes('Telegram')) srcClass = 'src-telegram';
        else if (item.source.includes('OCR')) srcClass = 'src-ocr';
        else if (item.source.includes('Screen')) srcClass = 'src-screen';

        tr.innerHTML = `
          <td>#${item.id}</td>
          <td style="font-size:0.78rem; color:var(--text-muted);">${item.created_at}</td>
          <td><span class="source-badge ${srcClass}">${item.source}</span></td>
          <td style="font-weight:500; max-width:320px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${item.content}">"${item.content}"</td>
          <td><span class="pred-badge-glow badge-${item.label}" style="font-size:0.75rem; padding:3px 8px;">${item.label_vn}</span></td>
          <td><strong>${item.confidence}%</strong></td>
          <td>${kwText}</td>
        `;
        tbody.appendChild(tr);
      });
    })
    .catch(err => console.error('Error loading history:', err));
}

function loadStats() {
  fetch('/api/stats')
    .then(r => r.json())
    .then(data => {
      document.getElementById('histTotal').textContent = data.total_scans;
      document.getElementById('histCleanPct').textContent = `${data.percentages.CLEAN}%`;
      document.getElementById('histCleanCount').textContent = `${data.counts.CLEAN} lượt`;

      document.getElementById('histOffPct').textContent = `${data.percentages.OFFENSIVE}%`;
      document.getElementById('histOffCount').textContent = `${data.counts.OFFENSIVE} lượt`;

      document.getElementById('histHatePct').textContent = `${data.percentages.HATE}%`;
      document.getElementById('histHateCount').textContent = `${data.counts.HATE} lượt`;

      // Stacked Bar
      document.getElementById('stackClean').style.width = `${data.percentages.CLEAN}%`;
      document.getElementById('stackOffensive').style.width = `${data.percentages.OFFENSIVE}%`;
      document.getElementById('stackHate').style.width = `${data.percentages.HATE}%`;
    })
    .catch(err => console.error('Error loading stats:', err));
}


// -------------------------------------------------------------
// SCROLL EFFECTS & REVEAL ANIMATIONS (INTERSECTION OBSERVER)
// -------------------------------------------------------------
function initScrollFeatures() {
  const progressBar = document.getElementById('scrollProgressBar');
  const btnTop = document.getElementById('btnScrollTop');

  // 1. Scroll Progress & Back-to-Top Toggle
  window.addEventListener('scroll', () => {
    const scrollY = window.scrollY;
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    const progress = docHeight > 0 ? (scrollY / docHeight) * 100 : 0;

    if (progressBar) {
      progressBar.style.width = `${progress}%`;
    }

    if (btnTop) {
      if (scrollY > 250) {
        btnTop.classList.add('visible');
      } else {
        btnTop.classList.remove('visible');
      }
    }
  }, { passive: true });

  if (btnTop) {
    btnTop.addEventListener('click', () => {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  // 2. IntersectionObserver for Scroll Reveals
  const revealElements = document.querySelectorAll('.reveal-on-scroll');
  if ('IntersectionObserver' in window && revealElements.length > 0) {
    const observer = new IntersectionObserver((entries, obs) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-revealed');
          obs.unobserve(entry.target);
        }
      });
    }, {
      threshold: 0.08,
      rootMargin: '0px 0px -40px 0px'
    });

    revealElements.forEach(el => observer.observe(el));
  } else {
    // Fallback if IntersectionObserver is not supported
    revealElements.forEach(el => el.classList.add('is-revealed'));
  }
}

// -------------------------------------------------------------
// KEYWORD HIGHLIGHTING ENGINE
// Highlights detected keywords inline with impact scores
// -------------------------------------------------------------
function buildHighlightedHTML(text, keywords, label, probabilities) {
  if (!text) return '';
  if (!keywords || keywords.length === 0) return escapeHTML(text);

  // Tính tỷ lệ vi phạm để phân bổ impact %
  let violationPct;
  if (label === 'HATE') {
    violationPct = probabilities.HATE;
  } else if (label === 'OFFENSIVE') {
    violationPct = probabilities.OFFENSIVE;
  } else {
    violationPct = Math.round((probabilities.OFFENSIVE + probabilities.HATE) * 10) / 10;
  }

  const numKw = keywords.length;
  const perKwImpact = numKw > 0 ? Math.round((violationPct / numKw) * 10) / 10 : 0;

  const cssClass = (label === 'OFFENSIVE' || label === 'CLEAN') ? 'kw-offensive' : '';
  const badgeClass = (label === 'OFFENSIVE' || label === 'CLEAN') ? 'impact-offensive' : '';

  // Tìm tất cả vị trí xuất hiện của từng từ khóa trên văn bản gốc
  const matches = [];
  keywords.forEach(kw => {
    if (!kw || !kw.trim()) return;
    const escapedKw = escapeRegExp(kw.trim());
    // Phù hợp ranh giới từ tiếng Việt có dấu
    const pattern = new RegExp(`(?<![a-zà-ỹ0-9_])${escapedKw}(?![a-zà-ỹ0-9_])`, 'gi');
    let m;
    while ((m = pattern.exec(text)) !== null) {
      matches.push({
        start: m.index,
        end: m.index + m[0].length,
        matchedText: m[0],
        kw: kw
      });
      if (m.index === pattern.lastIndex) pattern.lastIndex++;
    }
  });

  // Sắp xếp: vị trí xuất hiện trước lên đầu; nếu cùng vị trí thì cụm từ dài hơn ưu tiên trước
  matches.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));

  // Loại bỏ các đoạn trùng lặp / lồng ghép vào nhau
  const nonOverlapping = [];
  let lastEnd = -1;
  matches.forEach(m => {
    if (m.start >= lastEnd) {
      nonOverlapping.push(m);
      lastEnd = m.end;
    }
  });

  // Ghép chuỗi HTML an toàn không bao giờ làm hỏng thẻ hay lặp từ
  let html = '';
  let cursor = 0;
  nonOverlapping.forEach(m => {
    if (m.start > cursor) {
      html += escapeHTML(text.substring(cursor, m.start));
    }
    html += `<span class="kw-highlight ${cssClass}">${escapeHTML(m.matchedText)}</span><span class="kw-impact-badge ${badgeClass}">${perKwImpact}%</span>`;
    cursor = m.end;
  });

  if (cursor < text.length) {
    html += escapeHTML(text.substring(cursor));
  }

  return html;
}

function escapeHTML(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// -------------------------------------------------------------
// FULLSCREEN VIOLATION ALERT OVERLAY
// Shows a dramatic overlay when screen monitor detects violations
// -------------------------------------------------------------
let violationOverlayTimer = null;

function initViolationOverlay() {
  const overlay = document.getElementById('violationOverlay');
  const backdrop = document.getElementById('violationOverlayBackdrop');
  const dismissBtn = document.getElementById('voDismissBtn');

  if (!overlay) return;

  dismissBtn.addEventListener('click', () => {
    dismissViolationOverlay();
  });

  backdrop.addEventListener('click', () => {
    dismissViolationOverlay();
  });

  // Allow pressing Escape to dismiss
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && overlay.classList.contains('active')) {
      dismissViolationOverlay();
    }
  });
}

function showViolationOverlay(label, keywords, confidence) {
  const overlay = document.getElementById('violationOverlay');
  const card = document.getElementById('violationOverlayCard');
  const icon = document.getElementById('voIcon');
  const title = document.getElementById('voTitle');
  const kwRow = document.getElementById('voKeywordsRow');
  const confEl = document.getElementById('voConfidence');
  const dismissBtn = document.getElementById('voDismissBtn');
  const autoDismiss = document.getElementById('voAutoDismiss');

  if (!overlay) return;

  // Clear any existing timer
  if (violationOverlayTimer) {
    clearTimeout(violationOverlayTimer);
    violationOverlayTimer = null;
  }

  // Configure based on label
  const isHate = label === 'HATE';
  card.classList.toggle('overlay-offensive', !isHate);
  title.classList.toggle('vo-title-offensive', !isHate);
  dismissBtn.classList.toggle('vo-dismiss-offensive', !isHate);

  icon.textContent = isHate ? '🚨' : '⚠️';
  title.textContent = isHate
    ? '🔴 PHÁT HIỆN NỘI DUNG THÙ GHÉT (HATE SPEECH)'
    : '🟡 PHÁT HIỆN NỘI DUNG XÚC PHẠM (OFFENSIVE)';

  confEl.textContent = `${confidence}%`;

  // Build keyword chips
  kwRow.innerHTML = '';
  keywords.forEach(kw => {
    const chip = document.createElement('span');
    chip.className = `vo-kw-chip ${isHate ? '' : 'vo-kw-offensive'}`;
    chip.textContent = kw;
    kwRow.appendChild(chip);
  });

  // Show overlay
  overlay.classList.add('active');

  // Auto-dismiss after 8 seconds
  let countdown = 8;
  autoDismiss.textContent = `Tự đóng sau ${countdown} giây...`;

  const countdownInterval = setInterval(() => {
    countdown--;
    if (countdown > 0) {
      autoDismiss.textContent = `Tự đóng sau ${countdown} giây...`;
    } else {
      clearInterval(countdownInterval);
    }
  }, 1000);

  violationOverlayTimer = setTimeout(() => {
    clearInterval(countdownInterval);
    dismissViolationOverlay();
  }, 8000);

  // Store interval ref for cleanup
  overlay._countdownInterval = countdownInterval;
}

function dismissViolationOverlay() {
  const overlay = document.getElementById('violationOverlay');
  if (!overlay) return;

  overlay.classList.remove('active');

  if (violationOverlayTimer) {
    clearTimeout(violationOverlayTimer);
    violationOverlayTimer = null;
  }

  if (overlay._countdownInterval) {
    clearInterval(overlay._countdownInterval);
    overlay._countdownInterval = null;
  }
}

// -------------------------------------------------------------
// AUDIO ALERT ENGINE (Web Audio API)
// -------------------------------------------------------------
function playWarningBeep() {
  try {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) return;
    const ctx = new AudioContext();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(587.33, ctx.currentTime);
    osc.frequency.setValueAtTime(880.00, ctx.currentTime + 0.12);
    gain.gain.setValueAtTime(0.2, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.35);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.35);
  } catch (e) {
    // AudioContext might be restricted until user gesture
  }
}

// -------------------------------------------------------------
// 10. INTERACTIVE MODEL COMPARISON PLAYGROUND (CT 123 VS CT 1234)
// -------------------------------------------------------------
function initComparisonPlayground() {
  const compareInput = document.getElementById('compareInput');
  const compareCharCount = document.getElementById('compareCharCount');
  const btnRunCompare = document.getElementById('btnRunCompare');
  const btnClearCompare = document.getElementById('btnClearCompare');
  const compareResultsWrap = document.getElementById('compareResultsWrap');
  const tabNavCompare = document.getElementById('tabNavCompare');
  const modelCompareSection = document.getElementById('modelCompareSection');

  if (!compareInput || !btnRunCompare) return;

  // Jump from navigation tab to dedicated Tab Pane
  if (tabNavCompare) {
    tabNavCompare.addEventListener('click', () => {
      setTimeout(() => {
        if (compareInput) compareInput.focus();
      }, 150);
    });
  }

  // Update char count
  function updateCharCount() {
    if (compareCharCount) {
      compareCharCount.textContent = `${compareInput.value.length} ký tự`;
    }
  }

  compareInput.addEventListener('input', updateCharCount);

  // Keyboard shortcut Ctrl + Enter
  compareInput.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      runCompare();
    }
  });

  // Preset chips click
  const chips = document.querySelectorAll('.compare-chip');
  chips.forEach((chip) => {
    chip.addEventListener('click', () => {
      const text = chip.getAttribute('data-sample') || '';
      if (text) {
        compareInput.value = text;
        updateCharCount();
        runCompare();
      }
    });
  });

  // Clear button
  if (btnClearCompare) {
    btnClearCompare.addEventListener('click', () => {
      compareInput.value = '';
      updateCharCount();
      if (compareResultsWrap) {
        compareResultsWrap.style.display = 'none';
      }
      compareInput.focus();
    });
  }

  // Run button click
  btnRunCompare.addEventListener('click', runCompare);

  async function runCompare() {
    const text = compareInput.value.trim();
    if (!text) {
      showToast('Vui lòng nhập nội dung để đối sánh giữa 2 mô hình!', 'warning');
      compareInput.focus();
      return;
    }

    const origHtml = btnRunCompare.innerHTML;
    btnRunCompare.disabled = true;
    btnRunCompare.innerHTML = '<span class="pulse-dot"></span> <span>Đang suy luận cả 2 mô hình...</span>';

    try {
      const response = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      });

      const res = await response.json();
      if (!res.success) {
        showToast(res.error || 'Lỗi khi chạy đối sánh mô hình', 'danger');
        return;
      }

      displayComparisonResults(res);
      showToast('Đã đối sánh xong giữa PhoBERT-v3 (Không ngữ cảnh) và PhoBERT-v4 (Có ngữ cảnh)!', 'success');
    } catch (err) {
      console.error('[Compare Error]', err);
      showToast('Lỗi kết nối tới máy chủ khi đối sánh', 'danger');
    } finally {
      btnRunCompare.disabled = false;
      btnRunCompare.innerHTML = origHtml;
    }
  }

  function displayComparisonResults(data) {
    if (!compareResultsWrap) return;
    compareResultsWrap.style.display = 'block';

    const ct123 = data.ct123 || {};
    const ct1234 = data.ct1234 || {};
    const verdict = data.verdict || {};

    // 1. Render Verdict Insight Banner
    const verdictBanner = document.getElementById('compareVerdictBanner');
    const cvBadge = document.getElementById('cvBadge');
    const cvTitle = document.getElementById('cvTitle');
    const cvDetail = document.getElementById('cvDetail');
    const cvAcademic = document.getElementById('cvAcademic');

    if (verdictBanner) {
      verdictBanner.className = `compare-verdict-banner ${verdict.verdict_class || 'verdict-safe'}`;
      if (cvBadge) cvBadge.textContent = verdict.badge || 'ĐỐI SÁNH KẾT QUẢ';
      if (cvTitle) cvTitle.textContent = verdict.title || 'KẾT QUẢ PHÂN TÍCH ĐỐI SÁNH';
      if (cvDetail) cvDetail.textContent = verdict.detail || '';
      if (cvAcademic) cvAcademic.textContent = verdict.academic_note || '';
    }

    // 2. Render CT 123 (Đợt 1)
    const c123Badge = document.getElementById('c123Badge');
    const c123Conf = document.getElementById('c123Conf');
    const c123BarClean = document.getElementById('c123BarClean');
    const c123BarOff = document.getElementById('c123BarOff');
    const c123BarHate = document.getElementById('c123BarHate');
    const c123ValClean = document.getElementById('c123ValClean');
    const c123ValOff = document.getElementById('c123ValOff');
    const c123ValHate = document.getElementById('c123ValHate');
    const c123Note = document.getElementById('c123Note');

    if (c123Badge) {
      c123Badge.className = `col-label-badge badge-${ct123.label || 'CLEAN'}`;
      c123Badge.textContent = ct123.label_vn || 'AN TOÀN';
    }
    if (c123Conf) c123Conf.textContent = `${ct123.confidence || 0}%`;

    const p123 = ct123.probabilities || { CLEAN: 0, OFFENSIVE: 0, HATE: 0 };
    if (c123BarClean) c123BarClean.style.width = `${p123.CLEAN}%`;
    if (c123BarOff) c123BarOff.style.width = `${p123.OFFENSIVE}%`;
    if (c123BarHate) c123BarHate.style.width = `${p123.HATE}%`;
    if (c123ValClean) c123ValClean.textContent = `${p123.CLEAN}%`;
    if (c123ValOff) c123ValOff.textContent = `${p123.OFFENSIVE}%`;
    if (c123ValHate) c123ValHate.textContent = `${p123.HATE}%`;

    if (c123Note) {
      if (ct123.label !== 'CLEAN' && ct1234.label === 'CLEAN') {
        c123Note.className = 'col-eval-note eval-note-trap';
        c123Note.innerHTML = '⚠️ <strong>Hiện tượng bắt nhầm (False Positive):</strong> Mô hình phán quyết vi phạm do bắt nhầm từ khóa nhạy cảm trong câu giao tiếp đời sống lành mạnh.';
      } else if (ct123.label === 'HATE') {
        c123Note.className = 'col-eval-note';
        c123Note.innerHTML = '🛡️ Nhận diện chính xác phát ngôn Thù ghét độc hại.';
      } else {
        c123Note.className = 'col-eval-note';
        c123Note.innerHTML = `Phán quyết: ${ct123.label_vn}`;
      }
    }

    // 3. Render CT 1234 (Quán quân)
    const c1234Badge = document.getElementById('c1234Badge');
    const c1234Conf = document.getElementById('c1234Conf');
    const c1234BarClean = document.getElementById('c1234BarClean');
    const c1234BarOff = document.getElementById('c1234BarOff');
    const c1234BarHate = document.getElementById('c1234BarHate');
    const c1234ValClean = document.getElementById('c1234ValClean');
    const c1234ValOff = document.getElementById('c1234ValOff');
    const c1234ValHate = document.getElementById('c1234ValHate');
    const c1234Note = document.getElementById('c1234Note');

    if (c1234Badge) {
      c1234Badge.className = `col-label-badge badge-${ct1234.label || 'CLEAN'}`;
      c1234Badge.textContent = ct1234.label_vn || 'AN TOÀN';
    }
    if (c1234Conf) c1234Conf.textContent = `${ct1234.confidence || 0}%`;

    const p1234 = ct1234.probabilities || { CLEAN: 0, OFFENSIVE: 0, HATE: 0 };
    if (c1234BarClean) c1234BarClean.style.width = `${p1234.CLEAN}%`;
    if (c1234BarOff) c1234BarOff.style.width = `${p1234.OFFENSIVE}%`;
    if (c1234BarHate) c1234BarHate.style.width = `${p1234.HATE}%`;
    if (c1234ValClean) c1234ValClean.textContent = `${p1234.CLEAN}%`;
    if (c1234ValOff) c1234ValOff.textContent = `${p1234.OFFENSIVE}%`;
    if (c1234ValHate) c1234ValHate.textContent = `${p1234.HATE}%`;

    if (c1234Note) {
      if (ct123.label !== 'CLEAN' && ct1234.label === 'CLEAN') {
        c1234Note.className = 'col-eval-note eval-note-smart';
        c1234Note.innerHTML = '🎯 <strong>Cải tiến 4 khử bẫy thành công:</strong> Nhờ 1.544 mẫu quy tắc ngữ cảnh đa chiều, mô hình hiểu đúng giao tiếp lành mạnh và phân loại AN TOÀN (CLEAN) chính xác!';
      } else if (ct1234.label === 'HATE') {
        c1234Note.className = 'col-eval-note eval-note-smart';
        c1234Note.innerHTML = '🛡️ Nhận diện dứt khoát thù ghét với độ chuẩn xác cao, chặn đứng nguy cơ phát tán.';
      } else {
        c1234Note.className = 'col-eval-note eval-note-smart';
        c1234Note.innerHTML = `Phán quyết: ${ct1234.label_vn}`;
      }
    }

    // Scroll slightly so the user sees results smoothly
    compareResultsWrap.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  // Tự động kiểm tra câu ban đầu
  if (compareInput.value.trim()) {
    updateCharCount();
  }
}

