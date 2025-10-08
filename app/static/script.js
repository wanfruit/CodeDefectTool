$(document).ready(function () {
  const $lang = $('#language-select');
  const $code = $('#code-input');
  const $file = $('#file-input');
  const $btn = $('#analyze-btn');
  const $results = $('#results');
  const $loading = $('#loading');
  const $download = $('#download-btn');
  let lastReportHtml = null;
  let lastReportUrl = null;

  const extLangMap = {
    '.py': 'python',
    '.java': 'java',
    '.c': 'c',
    '.cpp': 'cpp',
    '.cc': 'cpp',
    '.cxx': 'cpp',
    '.js': 'javascript',
    '.mjs': 'javascript',
    '.jsx': 'javascript',
    '.ts': 'javascript',
    '.tsx': 'javascript'
  };

  function detectLanguageByExt(filename) {
    if (!filename) return null;
    const lower = filename.toLowerCase();
    const exts = Object.keys(extLangMap).sort((a, b) => b.length - a.length); // longer first
    for (const ext of exts) {
      if (lower.endsWith(ext)) return extLangMap[ext];
    }
    return null;
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&')
      .replace(/</g, '<')
      .replace(/>/g, '>')
      .replace(/"/g, '"')
      .replace(/'/g, '&#39;');
  }

  function preBlock(s, maxLen = 4000) {
    const text = typeof s === 'string' ? s : JSON.stringify(s, null, 2);
    const trimmed = text.length > maxLen ? text.slice(0, maxLen) + '\n...[trimmed]...' : text;
    return `<pre class="bg-light p-2 border rounded small" style="white-space:pre-wrap;max-height:320px;overflow:auto;">${escapeHtml(trimmed)}</pre>`;
  }

  function renderLinters(linters) {
    if (!linters) return '<div class="text-muted small">无</div>';
    const parts = [];
    if (linters.pylint) {
      if (linters.pylint.available === false) {
        parts.push(`<li>Pylint: <span class="text-warning">${escapeHtml(linters.pylint.reason || '不可用')}</span></li>`);
      } else {
        parts.push(`<li>Pylint (code=${linters.pylint.returncode}): ${preBlock(linters.pylint.stdout || '')}</li>`);
      }
    }
    if (linters.bandit) {
      if (linters.bandit.available === false) {
        parts.push(`<li>Bandit: <span class="text-warning">${escapeHtml(linters.bandit.reason || '不可用')}</span></li>`);
      } else {
        const results = linters.bandit.results || linters.bandit;
        parts.push(`<li>Bandit (code=${linters.bandit.returncode}): ${preBlock(results)}</li>`);
      }
    }
    return `<ul>${parts.join('')}</ul>`;
  }

  function renderSemgrep(sem) {
    if (!sem) return '<div class="text-muted small">无</div>';
    if (sem.available === false) {
      return `<div class="text-warning">Semgrep 不可用：${escapeHtml(sem.reason || '')}</div>`;
    }
    const findings = (sem.findings && Array.isArray(sem.findings.results)) ? sem.findings.results : [];
    if (!findings.length) {
      return '<div class="text-success">未命中本地规则（不代表绝对安全，仅表示当前规则集未触发）。</div>';
    }
    const items = findings.map((f, idx) => {
      const id = f.check_id || 'unknown';
      const sev = f.extra && f.extra.severity ? f.extra.severity : 'INFO';
      const msg = f.extra && f.extra.message ? f.extra.message : '';
      const path = f.path || '';
      const start = f.start || {};
      const line = start.line != null ? start.line : '-';
      return `<li><strong>[${escapeHtml(sev)}]</strong> ${escapeHtml(id)} - ${escapeHtml(msg)}<br><code>${escapeHtml(path)}:${escapeHtml(line)}</code></li>`;
    });
    return `<div><div class="mb-1">命中条目：${findings.length}</div><ol>${items.join('')}</ol></div>`;
  }

  function renderDynamic(dyn) {
    if (!dyn) return '<div class="text-muted small">未执行</div>';
    if (dyn.available === false) {
      return `<div class="text-warning">动态检测不可用：${escapeHtml(dyn.reason || '')}${dyn.tools ? ' ' + escapeHtml(JSON.stringify(dyn.tools)) : ''}</div>`;
    }
    const isBlank = (txt) => {
      if (txt == null) return true;
      const s = String(txt);
      return s.replace(/\s/g, '').length === 0;
    };
    let compile = '';
    if (dyn.compile) {
      const raw = (dyn.compile.stderr || dyn.compile.stdout || '');
      const cOut = isBlank(raw) ? '' : String(raw);
      compile = `
        <div class="mb-2">
          <div class="font-weight-bold">Compile</div>
          <div>returncode: ${escapeHtml(dyn.compile.returncode)}</div>
          ${cOut ? preBlock(cOut) : ''}
        </div>
      `;
    }
    let run = '<div class="text-muted small">未运行（可能编译失败）</div>';
    if (dyn.run) {
      const soRaw = (dyn.run.stdout || '');
      const seRaw = (dyn.run.stderr || '');
      const so = isBlank(soRaw) ? '' : String(soRaw);
      const se = isBlank(seRaw) ? '' : String(seRaw);
      run = `
        <div class="mb-2">
          <div class="font-weight-bold">Run</div>
          <div>returncode: ${escapeHtml(dyn.run.returncode)}</div>
          <div>time: ${escapeHtml(dyn.run.execution_time)}s, cpu(avg/max): ${escapeHtml(dyn.run.avg_cpu_usage)}/${escapeHtml(dyn.run.max_cpu_usage)}, mem(avg/max MB): ${escapeHtml(dyn.run.avg_mem_usage_mb)}/${escapeHtml(dyn.run.max_mem_usage_mb)}</div>
          ${so ? `<div class="mt-1">STDOUT</div>${preBlock(so)}` : ''}
          ${se ? `<div>STDERR</div>${preBlock(se)}` : ''}
        </div>
      `;
    }
    return compile + run;
  }

  function renderAIPrediction(ai) {
    if (!ai) return '<div class="text-muted small">未提供</div>';
    // 新结构：{ fast_tfidf: {...}, multilabel: {...}, ensemble: {...}, calibrated: {...} }
    const parts = [];

    // 校准后风险（融合静/动/启发式信号，降低 Hello world 等误报）
    const cal = ai.calibrated;
    if (cal && cal.available !== false && typeof cal.prob === 'number') {
      const p = Math.max(0, Math.min(1, cal.prob));
      const pct = (p * 100).toFixed(2);
      parts.push(`
        <div class="mb-3">
          <div><strong>Calibrated Risk</strong>（后验校准）：<span class="ml-1">${pct}%</span></div>
          <div class="progress" style="height:10px;">
            <div class="progress-bar ${p > 0.66 ? 'bg-danger' : (p > 0.33 ? 'bg-warning' : 'bg-success')}" role="progressbar" style="width:${pct}%;" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"></div>
          </div>
          <div class="small text-muted mt-1">基础概率：${escapeHtml(((cal.base_prob || 0) * 100).toFixed(2))}%</div>
        </div>
      `);
    }

    // Fast TF-IDF 自研模型
    const fast = ai.fast_tfidf;
    if (fast) {
      if (fast.available === false) {
        parts.push(`<div class="mb-2"><strong>Fast TF-IDF</strong>：<span class="text-warning">${escapeHtml(fast.reason || '未就绪')}</span></div>`);
      } else {
        const feats = Array.isArray(fast.top_features) ? fast.top_features : [];
        const lis = feats.map(([ng, score]) => `<li><code>${escapeHtml(String(ng))}</code> <span class="text-muted">贡献=${escapeHtml(String(score.toFixed ? score.toFixed(4) : score))}</span></li>`).join('');
        parts.push(`
          <div class="mb-3">
            <div><strong>Fast TF-IDF</strong>（轻量自研）：</div>
            <div>风险概率：<strong>${escapeHtml((fast.prob * 100).toFixed(2))}%</strong>，预测标签：<strong>${escapeHtml(String(fast.label))}</strong></div>
            ${feats.length ? `<div class="mt-1">Top 贡献特征：</div><ol>${lis}</ol>` : ''}
          </div>
        `);
      }
    }

    // 多标签 CodeBERT（可选，显示每类概率）
    const ml = ai.multilabel;
    if (ml) {
      if (ml.available === false) {
        parts.push(`<div class="mb-2"><strong>多标签 CodeBERT</strong>：<span class="text-warning">${escapeHtml(ml.reason || '未就绪')}</span></div>`);
      } else if (ml.probs) {
        const entries = Object.entries(ml.probs).sort((a,b)=>b[1]-a[1]).slice(0,10);
        const rows = entries.map(([k,v]) => `
          <tr>
            <td>${escapeHtml(k)}</td>
            <td style="width:60%;">
              <div class="progress" style="height:8px;">
                <div class="progress-bar ${v>0.66?'bg-danger':(v>0.33?'bg-warning':'bg-success')}" style="width:${(v*100).toFixed(1)}%"></div>
              </div>
            </td>
            <td class="text-right" style="width:80px;">${escapeHtml((v*100).toFixed(1))}%</td>
          </tr>
        `).join('');
        parts.push(`
          <div class="mb-3">
            <div class="d-flex align-items-center justify-content-between">
              <div><strong>多标签 CodeBERT</strong>（缺陷类型概率 Top10）：</div>
              <a class="btn btn-sm btn-outline-info" href="/types" target="_blank">所有可发现错误类型</a>
            </div>
            <div class="table-responsive mt-2">
              <table class="table table-sm table-borderless mb-0">
                <thead><tr><th>类型</th><th>概率</th><th class="text-right">数值</th></tr></thead>
                <tbody>${rows}</tbody>
              </table>
            </div>
          </div>
        `);
      }
    }

    // 深度融合模型（可选）
    const ens = ai.ensemble;
    if (ens) {
      if (ens.available === false) {
        parts.push(`<div class="mb-2"><strong>深度融合</strong>：<span class="text-warning">${escapeHtml(ens.reason || '未就绪')}</span></div>`);
      } else {
        // 规范化显示融合预测（避免直接展示原始 JSON）
        const vecRaw = ens.prediction;
        let vec = [];
        try {
          if (Array.isArray(vecRaw) && vecRaw.length === 1 && Array.isArray(vecRaw[0])) {
            vec = vecRaw[0];
          } else if (Array.isArray(vecRaw)) {
            vec = vecRaw;
          } else {
            vec = [];
          }
        } catch (e) { vec = []; }
        // 二分类：索引 0=正常，1=缺陷（根据后端 predicted_class 标注）
        const labels2 = ['正常', '缺陷'];
        // 归一化为概率（避免负值/非概率），S=sum；若 sum==0 则用 softmax
        let probs = [];
        const sum = vec.reduce((a,b)=>a+(isFinite(b)?Number(b):0),0);
        if (vec.length === 2) {
          if (sum > 0) {
            probs = vec.map(v => (isFinite(v)?Number(v):0) / sum);
          } else {
            // softmax
            const exps = vec.map(v => Math.exp(isFinite(v)?Number(v):0));
            const s = exps.reduce((a,b)=>a+b,0) || 1;
            probs = exps.map(e => e/s);
          }
        }
        const rows = (probs.length===2 ? probs : [0,0]).map((p, i) => `
          <tr>
            <td>${escapeHtml(labels2[i])}</td>
            <td style="width:60%;">
              <div class="progress" style="height:8px;">
                <div class="progress-bar ${p>0.66?'bg-danger':(p>0.33?'bg-warning':'bg-success')}" style="width:${(p*100).toFixed(1)}%"></div>
              </div>
            </td>
            <td class="text-right" style="width:80px;">${escapeHtml((p*100).toFixed(1))}%</td>
          </tr>
        `).join('');
        parts.push(`
          <div class="mb-2">
            <div><strong>深度融合</strong>（CodeBERT + MLP）：</div>
            <div class="table-responsive">
              <table class="table table-sm table-borderless mb-2">
                <thead><tr><th>类别</th><th>概率</th><th class="text-right">数值</th></tr></thead>
                <tbody>${rows}</tbody>
              </table>
            </div>
            <div>预测类别：<strong>${escapeHtml(String(ens.predicted_class))}</strong></div>
          </div>
        `);
      }
    }

    if (!parts.length) return '<div class="text-muted small">暂无 AI 结果</div>';
    return parts.join('');
  }

  function renderResults(res) {
    const langUsed = (res && res.language_used) ? res.language_used : ($lang.val() || 'python');
    const lintersBlock = (langUsed === 'python')
      ? (`<h6 class="font-weight-bold">Linters (Python)</h6>
          ${renderLinters(res.static_analysis && res.static_analysis.linters)}`)
      : '';
    const html = `
      <div class="card mb-3">
        <div class="card-header">Static Analysis <span class="small text-muted ml-2">语言：${escapeHtml(langUsed)}</span></div>
        <div class="card-body">
          ${lintersBlock}
          <h6 class="font-weight-bold ${lintersBlock ? 'mt-3' : ''}">Semgrep (多语言规则)</h6>
          ${renderSemgrep(res.static_analysis && res.static_analysis.semgrep)}
        </div>
      </div>
      <div class="card mb-3">
        <div class="card-header">Dynamic Analysis</div>
        <div class="card-body">
          ${renderDynamic(res.dynamic_analysis)}
        </div>
      </div>
      <div class="card mb-3">
        <div class="card-header">AI Prediction</div>
        <div class="card-body">
          ${renderAIPrediction(res.ai_prediction)}
        </div>
      </div>
    `;
    $results.html(html);
  }

  // Handle file upload
  $file.on('change', function (e) {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    const lang = detectLanguageByExt(f.name);
    if (lang) $lang.val(lang);
    const reader = new FileReader();
    reader.onload = function (ev) {
      $code.val(ev.target.result || '');
    };
    reader.onerror = function () {
      alert('读取文件失败');
    };
    reader.readAsText(f);
  });

  // Analyze click
  $btn.on('click', function () {
    const code = $code.val();
    const language = ($lang.val() || 'python');
    if (!code || !code.trim()) {
      alert('请先粘贴代码或选择文件。');
      return;
    }
    $loading.show();
    $results.empty();
    if (lastReportUrl) { try { URL.revokeObjectURL(lastReportUrl); } catch(e) {} lastReportUrl = null; }
    lastReportHtml = null;
    if ($download && $download.length) { $download.prop('disabled', true).off('click'); }

    $.ajax({
      url: '/analyze',
      type: 'POST',
      contentType: 'application/json',
      data: JSON.stringify({ code: code, language: language }),
      success: function (response) {
        renderResults(response);
        try {
          if (response && response.report_html && $download && $download.length) {
            lastReportHtml = response.report_html;
            const blob = new Blob([lastReportHtml], { type: 'text/html;charset=utf-8' });
            if (lastReportUrl) { try { URL.revokeObjectURL(lastReportUrl); } catch(e) {} }
            lastReportUrl = URL.createObjectURL(blob);
            $download.prop('disabled', false).off('click').on('click', function () {
              const a = document.createElement('a');
              a.href = lastReportUrl;
              a.download = 'defect_report_' + (language || 'code') + '_' + Date.now() + '.html';
              document.body.appendChild(a);
              a.click();
              document.body.removeChild(a);
            });
          } else if ($download && $download.length) {
            $download.prop('disabled', true).off('click');
          }
        } catch (e) {
          console.error(e);
          if ($download && $download.length) { $download.prop('disabled', true).off('click'); }
        }
      },
      error: function (err) {
        console.error(err);
        $results.html('<div class="text-danger">请求失败。</div>');
      },
      complete: function () {
        $loading.hide();
      }
    });
  });

  // Train Fast TF-IDF (self-designed AI) click
  $('#train-tfidf-btn').on('click', function () {
    const sample = parseInt($('#tfidf-sample').val() || '3000', 10);
    const $status = $('#train-status');
    $status.text('训练中…').show();

    $.ajax({
      url: '/train_fast_tfidf',
      type: 'POST',
      contentType: 'application/json',
      data: JSON.stringify({ sample_size: sample }),
      success: function (resp) {
        if (resp && resp.ok) {
          $status.text('训练完成：FastTFIDF 模型已启用');
        } else {
          $status.text('训练失败：' + escapeHtml((resp && resp.error) || '未知错误'));
        }
      },
      error: function () {
        $status.text('训练失败：请求错误');
      },
      complete: function () {
        setTimeout(function () { $status.fadeOut(); }, 4000);
      }
    });
  });

  // Train CodeBERT Multilabel click
  $('#train-ml-btn').on('click', function () {
    const $status = $('#ml-status');
    $status.text('训练中…').show();
    $.ajax({
      url: '/train_codebert_multilabel',
      type: 'POST',
      contentType: 'application/json',
      data: JSON.stringify({}), // 使用后端默认数据路径
      success: function (resp) {
        if (resp && resp.ok) {
          $status.text('训练完成：多标签 CodeBERT 已启用');
        } else {
          $status.text('训练失败：' + escapeHtml((resp && resp.error) || '未知错误'));
        }
      },
      error: function () { $status.text('训练失败：请求错误'); },
      complete: function () { setTimeout(function () { $status.fadeOut(); }, 5000); }
    });
  });

  // Train Deep Binary (CodeBERT + MLP) click
  $('#train-deep-btn').on('click', function () {
    const $status = $('#deep-status');
    $status.text('训练中（CodeBERT 二分类）…').show();
    $.ajax({
      url: '/train_codebert_binary',
      type: 'POST',
      contentType: 'application/json',
      data: JSON.stringify({}),
      success: function (resp1) {
        if (!(resp1 && resp1.ok)) {
          $status.text('训练失败（CodeBERT）：' + escapeHtml((resp1 && resp1.error) || '未知错误'));
          setTimeout(function () { $status.fadeOut(); }, 6000);
          return;
        }
        $status.text('训练中（自建 MLP）…');
        $.ajax({
          url: '/train_custom_mlp',
          type: 'POST',
          contentType: 'application/json',
          data: JSON.stringify({}),
          success: function (resp2) {
            if (resp2 && resp2.ok) {
              $status.text('训练完成：深度二分类与融合已启用');
            } else {
              $status.text('训练失败（MLP）：' + escapeHtml((resp2 && resp2.error) || '未知错误'));
            }
          },
          error: function () { $status.text('训练失败（MLP）：请求错误'); },
          complete: function () { setTimeout(function () { $status.fadeOut(); }, 6000); }
        });
      },
      error: function () { $status.text('训练失败（CodeBERT）：请求错误'); setTimeout(function () { $status.fadeOut(); }, 6000); }
    });
  });
});
