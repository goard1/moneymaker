package com.moneymaker.bot;

import android.annotation.SuppressLint;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import androidx.appcompat.app.AppCompatActivity;

import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;

import org.json.JSONObject;

public class MainActivity extends AppCompatActivity {

    private static final String[] NET_LABELS = {
            "Bybit Demo Trading (가상자금·권장)",
            "Bybit Testnet (테스트넷)",
            "Bybit Mainnet (⚠️ 실거래)",
            "로컬 페이퍼 트레이딩 (API 키 불필요)"
    };
    private static final String[] NET_VALUES = {"demo", "testnet", "mainnet", "paper"};

    private static final String[] PRESET_LABELS = {
            "공격형 (2.0배 스윕 · 1회차 AI 뉴스 게이트)",
            "방어형 (L2 부분 언와인드 · 1회차 AI 뉴스 게이트)",
            "AI 장세 스위칭 (A+B 하이브리드 · 기본 1배 페이퍼)",
            "AI 장세 스위칭 (변동성+DD 브레이크 안전형 페이퍼)",
            "📈 로스 1H 안정형 (EMA200 · 1:3 · 12코인)",
            "🔥 로스 급등 스캐너 (거래량 2.5배↑ · 15m)"
    };
    private static final String[] PRESET_VALUES = {"preset1", "defensive", "ai_regime", "ai_regime_safe", "ross_1h", "ross_scanner"};

    private static final String[] COMP_LABELS = {
            "90/10 래칫 복리 (상한 없음 · 청산 시 남은 자산 10%)",
            "계단식 10% 복리 ($10,000+ 이후 증액)",
            "고정 $1,000 (복리 OFF)"
    };
    private static final String[] COMP_VALUES = {"ratchet", "step10", "fixed"};

    private static final String[] AI_LABELS = {
            "무료 로컬 정량 AI (API 키 불필요)",
            "무료 Google Gemini AI (키 입력)",
            "AI 끄기 (순수 퀀트)"
    };
    private static final String[] AI_VALUES = {"local", "gemini", "off"};

    private final Handler handler = new Handler(Looper.getMainLooper());
    private TextView statusBanner;
    private TextView urlInfoText;
    private TextView lastLogText;
    private Spinner netSpinner, presetSpinner, compSpinner, aiSpinner;
    private Switch autoSweepSwitch;
    private EditText bybitKeyInput, bybitSecretInput, geminiKeyInput;
    private ScrollView setupPane;
    private LinearLayout chartPane;
    private LinearLayout nativeHeader;
    private LinearLayout webBar;
    private WebView webView;
    private Button tabSetupBtn, tabChartBtn;
    private boolean webLoaded = false;
    private boolean isChartTab = false;
    private int lastWebScrollY = 0;

    private final Runnable autoHideBarsRunnable = new Runnable() {
        @Override
        public void run() {
            if (isChartTab && lastWebScrollY > 20) {
                if (nativeHeader != null) nativeHeader.setVisibility(View.GONE);
                if (webBar != null) webBar.setVisibility(View.GONE);
            }
        }
    };

    private final Runnable statusPoller = new Runnable() {
        @Override
        public void run() {
            refreshStatusAsync();
            handler.postDelayed(this, 4000);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (!Python.isStarted()) {
            Python.start(new AndroidPlatform(getApplicationContext()));
        }
        buildUi();
        initWorkspaceAsync();
        handler.postDelayed(statusPoller, 1500);
    }

    @Override
    protected void onDestroy() {
        handler.removeCallbacks(statusPoller);
        handler.removeCallbacks(autoHideBarsRunnable);
        super.onDestroy();
    }

    @SuppressLint("SetJavaScriptEnabled")
    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0B0F17"));

        // Top Header + Tabs (slimmed so chart gets maximum vertical space)
        nativeHeader = new LinearLayout(this);
        LinearLayout header = nativeHeader;
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setPadding(16, 14, 16, 10);
        header.setBackgroundColor(Color.parseColor("#131722"));
        header.setGravity(Gravity.CENTER_VERTICAL);

        TextView title = new TextView(this);
        title.setText("🚀 MONEYMAKER");
        title.setTextColor(Color.WHITE);
        title.setTextSize(14);
        title.setTypeface(null, Typeface.BOLD);
        LinearLayout.LayoutParams titleLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        header.addView(title, titleLp);

        tabSetupBtn = makeSmallBtn("⚙️ 설정", "#2962FF");
        tabChartBtn = makeSmallBtn("📊 차트", "#1E222D");
        tabSetupBtn.setOnClickListener(v -> switchTab(true));
        tabChartBtn.setOnClickListener(v -> switchTab(false));
        header.addView(tabSetupBtn);
        header.addView(tabChartBtn);
        root.addView(header);

        // ==================== TAB 1: SETUP & CONTROL ====================
        setupPane = new ScrollView(this);
        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(32, 24, 32, 48);

        // Status Card
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackgroundColor(Color.parseColor("#131722"));
        card.setPadding(28, 24, 28, 24);

        statusBanner = new TextView(this);
        statusBanner.setText("⏳ 엔진 초기화 중...");
        statusBanner.setTextColor(Color.parseColor("#F59E0B"));
        statusBanner.setTextSize(15);
        statusBanner.setTypeface(null, Typeface.BOLD);
        card.addView(statusBanner);

        urlInfoText = new TextView(this);
        urlInfoText.setText("PC 차트 / 모바일 모니터 주소 준비 중...");
        urlInfoText.setTextColor(Color.parseColor("#60A5FA"));
        urlInfoText.setTextSize(12);
        urlInfoText.setPadding(0, 8, 0, 4);
        card.addView(urlInfoText);

        lastLogText = new TextView(this);
        lastLogText.setText("최근 로그: -");
        lastLogText.setTextColor(Color.parseColor("#9CA3AF"));
        lastLogText.setTextSize(11);
        card.addView(lastLogText);
        body.addView(card);

        // Control Buttons Row
        LinearLayout ctrlRow = new LinearLayout(this);
        ctrlRow.setOrientation(LinearLayout.HORIZONTAL);
        ctrlRow.setPadding(0, 20, 0, 12);
        Button startBtn = makeActionBtn("▶ 24시간 봇 시작", "#089981");
        Button stopBtn = makeActionBtn("⏹ 봇 중지", "#F23645");
        startBtn.setOnClickListener(v -> onStartClicked());
        stopBtn.setOnClickListener(v -> onStopClicked());
        ctrlRow.addView(startBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        View spacer = new View(this);
        ctrlRow.addView(spacer, new LinearLayout.LayoutParams(16, 1));
        ctrlRow.addView(stopBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        body.addView(ctrlRow);

        // Spinners
        netSpinner = addLabeledSpinner(body, "1. 실행 네트워크 (Demo / Testnet / Mainnet)", NET_LABELS);
        presetSpinner = addLabeledSpinner(body, "2. 전략 프리셋 (L3+ AI 차단 ON)", PRESET_LABELS);
        compSpinner = addLabeledSpinner(body, "3. 복리 방식 (계좌 분리 유지)", COMP_LABELS);
        aiSpinner = addLabeledSpinner(body, "4. AI 보조 엔진 (무료 지원)", AI_LABELS);

        // 5. Auto Vault Isolation Toggle (UNIFIED -> FUND)
        LinearLayout sweepCard = new LinearLayout(this);
        sweepCard.setOrientation(LinearLayout.VERTICAL);
        sweepCard.setBackgroundColor(Color.parseColor("#1E222D"));
        sweepCard.setPadding(24, 18, 24, 18);
        LinearLayout.LayoutParams sweepCardLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        sweepCardLp.topMargin = 16;

        autoSweepSwitch = new Switch(this);
        autoSweepSwitch.setText("5. 자동 금고 격리 (UNIFIED → FUND)");
        autoSweepSwitch.setTextColor(Color.parseColor("#FFFFFF"));
        autoSweepSwitch.setTextSize(13);
        autoSweepSwitch.setTypeface(null, Typeface.BOLD);
        sweepCard.addView(autoSweepSwitch);

        TextView sweepHint = new TextView(this);
        sweepHint.setText("목표 도달 시 수익 90%를 같은 계좌 FUND 금고로 자동 이체 (Bybit API에 Account Transfer 권한 필요 · Demo에서는 자동 생략)");
        sweepHint.setTextColor(Color.parseColor("#9CA3AF"));
        sweepHint.setTextSize(11);
        sweepHint.setPadding(0, 6, 0, 0);
        sweepCard.addView(sweepHint);
        body.addView(sweepCard, sweepCardLp);

        // API Keys
        bybitKeyInput = addLabeledInput(body, "Bybit API Key", "BYBIT_API_KEY 입력", false);
        bybitSecretInput = addLabeledInput(body, "Bybit API Secret", "BYBIT_API_SECRET 입력", true);
        geminiKeyInput = addLabeledInput(body, "무료 Google Gemini API Key (선택)", "AIza... (무료 로컬 AI 사용 시 비워두세요)", true);

        // Save + Helper Buttons
        Button saveBtn = makeActionBtn("💾 설정 저장 (.env)", "#2962FF");
        saveBtn.setOnClickListener(v -> saveCurrentSettings(true));
        LinearLayout.LayoutParams saveLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        saveLp.topMargin = 20;
        body.addView(saveBtn, saveLp);

        LinearLayout utilRow = new LinearLayout(this);
        utilRow.setOrientation(LinearLayout.HORIZONTAL);
        utilRow.setPadding(0, 14, 0, 0);

        Button gemBtn = makeSmallBtn("🔗 무료 Gemini 키 발급", "#1E222D");
        gemBtn.setOnClickListener(v -> startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse("https://aistudio.google.com/apikey"))));
        Button batBtn = makeSmallBtn("🔋 절전 제외 설정", "#1E222D");
        batBtn.setOnClickListener(v -> openBatterySettings());
        utilRow.addView(gemBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        View sp2 = new View(this);
        utilRow.addView(sp2, new LinearLayout.LayoutParams(12, 1));
        utilRow.addView(batBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        body.addView(utilRow);

        TextView tip = new TextView(this);
        tip.setText("\n💡 공기계 24시간 운영 팁:\n• 삼성 갤럭시: 설정 → 배터리 → 배터리 보호(80% 제한) 필수\n• 집 밖에서 접속 시 Tailscale 무료 앱 설치 권장");
        tip.setTextColor(Color.parseColor("#9CA3AF"));
        tip.setTextSize(11.5f);
        body.addView(tip);

        setupPane.addView(body);
        root.addView(setupPane, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        // ==================== TAB 2: EMBEDDED WEBVIEW ====================
        chartPane = new LinearLayout(this);
        chartPane.setOrientation(LinearLayout.VERTICAL);
        chartPane.setVisibility(View.GONE);

        webBar = new LinearLayout(this);
        webBar.setOrientation(LinearLayout.HORIZONTAL);
        webBar.setBackgroundColor(Color.parseColor("#1E222D"));
        webBar.setPadding(8, 4, 8, 4);
        Button btnMob = makeSmallBtn("📱 모바일", "#2962FF");
        Button btnFull = makeSmallBtn("📈 차트", "#131722");
        Button btnReload = makeSmallBtn("↻ 새로고침", "#131722");
        btnMob.setOnClickListener(v -> webView.loadUrl("http://127.0.0.1:8765/mobile"));
        btnFull.setOnClickListener(v -> webView.loadUrl("http://127.0.0.1:8765/"));
        btnReload.setOnClickListener(v -> webView.reload());
        webBar.addView(btnMob);
        webBar.addView(btnFull);
        webBar.addView(btnReload);
        chartPane.addView(webBar);

        webView = new WebView(this);
        WebSettings ws = webView.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setUseWideViewPort(true);
        ws.setLoadWithOverviewMode(false);
        // Disable WebView page-level zoom so 2-finger pinch & 1-finger drag go directly to #chartCanvas
        ws.setSupportZoom(false);
        ws.setBuiltInZoomControls(false);
        ws.setDisplayZoomControls(false);
        webView.setWebViewClient(new WebViewClient());
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            webView.setOnScrollChangeListener((v, scrollX, scrollY, oldScrollX, oldScrollY) -> {
                lastWebScrollY = scrollY;
                handler.removeCallbacks(autoHideBarsRunnable);
                if (scrollY <= 15) {
                    if (nativeHeader != null) nativeHeader.setVisibility(View.VISIBLE);
                    if (webBar != null) webBar.setVisibility(View.VISIBLE);
                } else {
                    handler.postDelayed(autoHideBarsRunnable, 3000);
                }
            });
        }
        chartPane.addView(webView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        root.addView(chartPane, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        setContentView(root);
    }

    private void switchTab(boolean showSetup) {
        isChartTab = !showSetup;
        handler.removeCallbacks(autoHideBarsRunnable);
        if (nativeHeader != null) nativeHeader.setVisibility(View.VISIBLE);
        if (webBar != null) webBar.setVisibility(View.VISIBLE);
        setupPane.setVisibility(showSetup ? View.VISIBLE : View.GONE);
        chartPane.setVisibility(showSetup ? View.GONE : View.VISIBLE);
        tabSetupBtn.setBackgroundColor(Color.parseColor(showSetup ? "#2962FF" : "#1E222D"));
        tabChartBtn.setBackgroundColor(Color.parseColor(showSetup ? "#1E222D" : "#2962FF"));
        if (!showSetup && !webLoaded) {
            webLoaded = true;
            webView.loadUrl("http://127.0.0.1:8765/");
        }
    }

    private void initWorkspaceAsync() {
        new Thread(() -> {
            try {
                PyObject bridge = Python.getInstance().getModule("android_bridge");
                String statusJson = bridge.callAttr("init_workspace", getFilesDir().getAbsolutePath()).toString();
                String settingsJson = bridge.callAttr("get_settings_json").toString();
                handler.post(() -> {
                    applySettingsToUi(settingsJson);
                    applyStatusToUi(statusJson);
                });
            } catch (Exception e) {
                handler.post(() -> statusBanner.setText("❌ 초기화 오류: " + e.getMessage()));
            }
        }).start();
    }

    private void refreshStatusAsync() {
        new Thread(() -> {
            try {
                PyObject bridge = Python.getInstance().getModule("android_bridge");
                String statusJson = bridge.callAttr("get_status_json").toString();
                handler.post(() -> applyStatusToUi(statusJson));
            } catch (Exception ignored) {
            }
        }).start();
    }

    private void applySettingsToUi(String jsonStr) {
        try {
            JSONObject o = new JSONObject(jsonStr);
            bybitKeyInput.setText(o.optString("bybit_api_key", ""));
            bybitSecretInput.setText(o.optString("bybit_api_secret", ""));
            geminiKeyInput.setText(o.optString("gemini_api_key", ""));
            setSpinnerByValue(netSpinner, NET_VALUES, o.optString("network", "demo"));
            setSpinnerByValue(presetSpinner, PRESET_VALUES, o.optString("preset", "preset1"));
            setSpinnerByValue(compSpinner, COMP_VALUES, o.optString("compound_mode", "ratchet"));
            setSpinnerByValue(aiSpinner, AI_VALUES, o.optString("ai_mode", "local"));
            String xfer = o.optString("auto_sweep_transfer", "false").trim().toLowerCase();
            autoSweepSwitch.setChecked(
                    "internal".equals(xfer) || "inter".equals(xfer) || "same_uid".equals(xfer)
            );
        } catch (Exception ignored) {
        }
    }

    private void applyStatusToUi(String jsonStr) {
        try {
            JSONObject o = new JSONObject(jsonStr);
            boolean running = o.optBoolean("running", false);
            String urlPc = o.optString("url_pc", "http://127.0.0.1:8765");
            String urlMob = o.optString("url_mobile", "http://127.0.0.1:8765/mobile");
            String lastErr = o.optString("last_error", "");
            String lastLog = o.optString("last_log", "");

            if (running) {
                statusBanner.setText("🟢 24시간 자동매매 봇 실행 중");
                statusBanner.setTextColor(Color.parseColor("#089981"));
            } else {
                statusBanner.setText("⚪ 봇 대기 중 (차트 서버는 실행 중)");
                statusBanner.setTextColor(Color.parseColor("#F59E0B"));
            }
            urlInfoText.setText("PC 차트: " + urlPc + "\n모바일: " + urlMob);
            if (!lastErr.isEmpty()) {
                lastLogText.setText("⚠️ " + lastErr);
                lastLogText.setTextColor(Color.parseColor("#F23645"));
            } else if (!lastLog.isEmpty()) {
                lastLogText.setText(lastLog);
                lastLogText.setTextColor(Color.parseColor("#9CA3AF"));
            }
        } catch (Exception ignored) {
        }
    }

    private void saveCurrentSettings(boolean showToast) {
        String key = bybitKeyInput.getText().toString().trim();
        String sec = bybitSecretInput.getText().toString().trim();
        String gem = geminiKeyInput.getText().toString().trim();
        String net = NET_VALUES[netSpinner.getSelectedItemPosition()];
        String preset = PRESET_VALUES[presetSpinner.getSelectedItemPosition()];
        String comp = COMP_VALUES[compSpinner.getSelectedItemPosition()];
        String ai = AI_VALUES[aiSpinner.getSelectedItemPosition()];
        String autoSweep = autoSweepSwitch.isChecked() ? "internal" : "false";

        new Thread(() -> {
            try {
                PyObject bridge = Python.getInstance().getModule("android_bridge");
                String statusJson = bridge.callAttr(
                        "save_settings", key, sec, net, preset, comp, ai, gem, autoSweep
                ).toString();
                handler.post(() -> {
                    applyStatusToUi(statusJson);
                    if (showToast) {
                        Toast.makeText(this, "✅ 설정이 .env 에 저장되었습니다.", Toast.LENGTH_SHORT).show();
                    }
                });
            } catch (Exception e) {
                handler.post(() -> Toast.makeText(this, "저장 오류: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        }).start();
    }

    private void onStartClicked() {
        String net = NET_VALUES[netSpinner.getSelectedItemPosition()];
        if ("mainnet".equals(net)) {
            new AlertDialog.Builder(this)
                    .setTitle("⚠️ Bybit MAINNET 실거래 확인")
                    .setMessage("실제 USDT 자금으로 거래가 실행됩니다.\n$1,000 서브계정 격리를 확인하셨습니까?")
                    .setPositiveButton("실거래 시작", (d, w) -> launchForegroundBot())
                    .setNegativeButton("취소", null)
                    .show();
        } else {
            launchForegroundBot();
        }
    }

    private void launchForegroundBot() {
        saveCurrentSettings(false);
        Intent svc = new Intent(this, BotForegroundService.class);
        svc.setAction(BotForegroundService.ACTION_START);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(svc);
        } else {
            startService(svc);
        }
        Toast.makeText(this, "🚀 24시간 자동매매 봇을 시작합니다.", Toast.LENGTH_SHORT).show();
        handler.postDelayed(this::refreshStatusAsync, 1200);
    }

    private void onStopClicked() {
        Intent svc = new Intent(this, BotForegroundService.class);
        svc.setAction(BotForegroundService.ACTION_STOP);
        startService(svc);
        Toast.makeText(this, "⏹ 봇을 중지합니다.", Toast.LENGTH_SHORT).show();
        handler.postDelayed(this::refreshStatusAsync, 800);
    }

    private void openBatterySettings() {
        try {
            Intent intent = new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS);
            intent.setData(Uri.parse("package:" + getPackageName()));
            startActivity(intent);
        } catch (Exception e) {
            startActivity(new Intent(Settings.ACTION_SETTINGS));
        }
    }

    private Spinner addLabeledSpinner(LinearLayout parent, String label, String[] items) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(Color.parseColor("#D1D4DC"));
        tv.setTextSize(12);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setPadding(0, 18, 0, 6);
        parent.addView(tv);

        Spinner sp = new Spinner(this);
        sp.setBackgroundColor(Color.parseColor("#1E222D"));
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, items);
        sp.setAdapter(adapter);
        parent.addView(sp);
        return sp;
    }

    private EditText addLabeledInput(LinearLayout parent, String label, String hint, boolean isPassword) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(Color.parseColor("#D1D4DC"));
        tv.setTextSize(12);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setPadding(0, 16, 0, 4);
        parent.addView(tv);

        EditText et = new EditText(this);
        et.setHint(hint);
        et.setHintTextColor(Color.parseColor("#6B7280"));
        et.setTextColor(Color.WHITE);
        et.setBackgroundColor(Color.parseColor("#1E222D"));
        et.setPadding(20, 18, 20, 18);
        et.setSingleLine(true);
        if (isPassword) {
            et.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        }
        parent.addView(et);
        return et;
    }

    private Button makeActionBtn(String text, String hexColor) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextColor(Color.WHITE);
        b.setBackgroundColor(Color.parseColor(hexColor));
        b.setAllCaps(false);
        b.setTextSize(13.5f);
        b.setTypeface(null, Typeface.BOLD);
        return b;
    }

    private Button makeSmallBtn(String text, String hexColor) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextColor(Color.WHITE);
        b.setBackgroundColor(Color.parseColor(hexColor));
        b.setAllCaps(false);
        b.setTextSize(11.5f);
        b.setPadding(16, 8, 16, 8);
        return b;
    }

    private void setSpinnerByValue(Spinner sp, String[] values, String target) {
        for (int i = 0; i < values.length; i++) {
            if (values[i].equalsIgnoreCase(target)) {
                sp.setSelection(i);
                return;
            }
        }
    }
}
