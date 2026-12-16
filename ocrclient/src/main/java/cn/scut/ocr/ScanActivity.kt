package cn.scut.ocr

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.isVisible
import androidx.lifecycle.lifecycleScope
import cn.scut.ocr.databinding.ScanPageBinding
import com.bumptech.glide.Glide
import com.bumptech.glide.load.DecodeFormat
import com.bumptech.glide.load.resource.bitmap.DownsampleStrategy
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

class ScanActivity : AppCompatActivity() {
    private lateinit var ui: ScanPageBinding
    private val app get() = application as ReaderApp
    private val router get() = app.router
    private val config get() = app.config
    private val partitioner get() = app.partitioner

    private var image: Bitmap? = null
    private var rawJpegBytes: ByteArray? = null
    private var lastRecognizedText: String = ""
    private var confirmed = false
    private var busy = false
    private var expanded = false
    private var serverExpanded = false

    private val mode: Mode
        get() = when (ui.modes.checkedRadioButtonId) {
            R.id.cloud -> Mode.CLOUD
            R.id.hybrid -> Mode.HYBRID
            R.id.automatic -> Mode.AUTO
            else -> Mode.LOCAL
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = ScanPageBinding.inflate(layoutInflater)
        setContentView(ui.root)
        confirmed = savedInstanceState?.getBoolean("confirmed") == true
        expanded = savedInstanceState?.getBoolean("expanded") == true
        serverExpanded = savedInstanceState?.getBoolean("serverExpanded") == true

        setupParameters()
        setupServerPanel()

        ui.expand.setOnClickListener {
            expanded = !expanded
            showParameters()
        }
        ui.expandServer.setOnClickListener {
            serverExpanded = !serverExpanded
            showServerPanel()
        }
        ui.modes.setOnCheckedChangeListener { _, _ -> updateMode() }
        ui.confirm.setOnClickListener {
            confirmed = true
            showSettings()
        }
        ui.again.setOnClickListener { showSettings() }
        ui.copyText.setOnClickListener { copyResultText() }
        ui.back.setOnClickListener { finish() }
        ui.recognize.setOnClickListener { recognize() }
        loadImage()
    }

    private fun setupServerPanel() {
        ui.serverUrlInput.setText(config.serverUrl)
        ui.presetDirect.setOnClickListener { applyPreset("Direct", 8000, "直连公网 (无限速)") }
        ui.presetN1.setOnClickListener { applyPreset("N1", 8001, "N1: 20 Mbps / +20 ms RTT") }
        ui.presetN2.setOnClickListener { applyPreset("N2", 8002, "N2: 5 Mbps / +80 ms RTT") }
        ui.presetN3.setOnClickListener { applyPreset("N3", 8003, "N3: 1 Mbps / +200 ms RTT") }
        ui.probeServer.setOnClickListener { probeCurrentServer() }
    }

    private fun syncServerUrlFromInput(): String {
        val raw = ui.serverUrlInput.text?.toString().orEmpty().trim()
        val normalized = OcrConfig.normalizeBaseUrl(raw)
        if (normalized != config.serverUrl) {
            config.serverUrl = normalized
            partitioner.invalidateProbeCache()
        }
        if (ui.serverUrlInput.text?.toString() != normalized) {
            ui.serverUrlInput.setText(normalized)
        }
        return normalized
    }

    private fun applyPreset(profile: String, port: Int, desc: String) {
        syncServerUrlFromInput()
        val updated = config.applyPortPreset(profile, port)
        partitioner.invalidateProbeCache()
        ui.serverUrlInput.setText(updated)
        ui.probeStatus.text = "已切换档位：$desc\n当前地址：$updated"
        updateMode()
    }

    private fun probeCurrentServer() {
        val url = syncServerUrlFromInput()
        ui.probeServer.isEnabled = false
        ui.probeStatus.text = "正在探测 $url …"
        lifecycleScope.launch {
            try {
                val res = withContext(Dispatchers.IO) {
                    partitioner.probe(url, forceRefresh = true)
                }
                ui.probeStatus.text = if (res.ok) {
                    String.format(
                        Locale.US,
                        "连接正常 (%s) | RTT %.1f ms | 估计上行 %.2f Mbps",
                        res.model, res.rttMs, res.uploadBandwidthMbps
                    )
                } else {
                    "连接失败：${res.message}（动态模式将自动回退本地）"
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                ui.probeStatus.text = "探测出错：${e.message ?: e.javaClass.simpleName}"
            } finally {
                ui.probeServer.isEnabled = true
            }
        }
    }

    private fun loadImage() = lifecycleScope.launch {
        ui.status.text = "正在读取图片…"
        try {
            val loaded = withContext(Dispatchers.IO) {
                val uri = intent.data ?: throw IllegalStateException("缺少图片 URI")
                val manager = Glide.with(applicationContext)
                val target = manager.asBitmap().load(uri)
                    .format(DecodeFormat.PREFER_ARGB_8888).disallowHardwareConfig()
                    .downsample(DownsampleStrategy.AT_MOST).submit(4096, 4096)
                val bitmap = try {
                    target.get().copy(Bitmap.Config.ARGB_8888, false)
                        ?: throw IllegalStateException("无法解码图片")
                } finally {
                    manager.clear(target)
                }
                // Preserve original JPEG bytes only when exact dimensions match (avoid EXIF/scale mismatch)
                val passthroughBytes = runCatching {
                    contentResolver.openInputStream(uri)?.use { it.readBytes() }
                }.getOrNull()?.takeIf { bytes ->
                    if (bytes.size < 4 || bytes[0] != 0xFF.toByte() || bytes[1] != 0xD8.toByte()) {
                        false
                    } else {
                        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)
                        opts.outWidth == bitmap.width && opts.outHeight == bitmap.height
                    }
                }
                Pair(bitmap, passthroughBytes)
            }
            image = loaded.first
            rawJpegBytes = loaded.second
            ui.photo.setImageBitmap(loaded.first)
            ui.status.text = dimensions()
            ui.confirm.isEnabled = true
            if (confirmed) showSettings()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            ui.confirm.isEnabled = false
            ui.status.text = "无法读取图片，请返回首页重新选择。"
        }
    }

    private fun dimensions(): String {
        val bmp = image ?: return ""
        val kb = rawJpegBytes?.let { String.format(Locale.US, " · %.1f KB", it.size / 1024.0) } ?: ""
        return "识别图像  ${bmp.width} × ${bmp.height} px$kb"
    }

    private fun showSettings() {
        ui.heading.text = "识别设置"
        ui.confirm.isVisible = false
        ui.options.isVisible = true
        ui.output.isVisible = false
        ui.photo.setImageBitmap(image)
        ui.photo.contentDescription = "待识别图片"
        ui.status.text = dimensions()
        showServerPanel()
        showParameters()
        updateMode()
    }

    private fun showServerPanel() {
        ui.serverPanel.isVisible = serverExpanded
        ui.expandServer.text = if (serverExpanded) "收起服务器与网络设置" else "展开服务器与网络设置"
    }

    private fun showParameters() {
        ui.parameters.isVisible = expanded
        ui.expand.text = if (expanded) "收起 OCR 参数" else "展开 OCR 参数"
    }

    private fun updateMode() {
        val selected = mode
        val available = router.isAvailable(selected)
        val url = config.serverUrl
        ui.availability.text = when {
            !available -> "${selected.label}服务尚未接入，请选择其他模式。"
            selected == Mode.LOCAL -> "图片将在本机离线处理 (PP-OCRv5)。"
            selected == Mode.CLOUD -> "原图将上传至云端执行完整 OCR：$url"
            selected == Mode.HYBRID -> "本机执行文本检测与裁剪，文字区域上传云端识别：$url"
            else -> "动态探测网络与图片规模，在 P0/P1/P2 中自动择优（离线自动回退本地）。"
        }
        ui.recognize.isEnabled = available && !busy && image != null
    }

    private fun setupParameters() {
        slider(ui.resize, ui.resizeLabel, "最长边缩放", 10, 100, 100) { "$it%" }
        slider(ui.padding, ui.paddingLabel, "图像补边", 0, 100, 50) { "$it px" }
        slider(ui.score, ui.scoreLabel, "文本框置信度阈值", 1, 100, 50) { (it / 100f).toString() }
        slider(ui.threshold, ui.thresholdLabel, "二值化阈值", 1, 100, 30) { (it / 100f).toString() }
        slider(ui.unclip, ui.unclipLabel, "文本框扩张倍率", 10, 30, 16) { (it / 10f).toString() }
        ui.angle.setOnCheckedChangeListener { _, checked -> ui.majority.isEnabled = checked }
    }

    private fun slider(
        bar: SeekBar,
        label: TextView,
        name: String,
        min: Int,
        max: Int,
        initial: Int,
        format: (Int) -> String
    ) {
        fun update(progress: Int) {
            label.text = "$name    ${format(min + progress)}"
            bar.contentDescription = label.text
        }
        bar.max = max - min
        bar.progress = initial - min
        update(bar.progress)
        bar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) = update(value)
            override fun onStartTrackingTouch(bar: SeekBar) {}
            override fun onStopTrackingTouch(bar: SeekBar) {}
        })
    }

    private fun recognize() {
        val bitmap = image ?: return
        val requested = mode
        if (!router.isAvailable(requested) || busy) return
        if (requested != Mode.LOCAL) {
            syncServerUrlFromInput()
        }

        val scalePercent = 10 + ui.resize.progress
        val maxSideLen = if (scalePercent >= 100) {
            0
        } else {
            (maxOf(bitmap.width, bitmap.height) * scalePercent / 100).coerceAtLeast(1)
        }
        val options = OcrOptions(
            maxSideLen = maxSideLen,
            padding = ui.padding.progress,
            boxScoreThresh = (1 + ui.score.progress) / 100f,
            boxThresh = (1 + ui.threshold.progress) / 100f,
            unClipRatio = (10 + ui.unclip.progress) / 10f,
            doAngle = ui.angle.isChecked,
            mostAngle = ui.angle.isChecked && ui.majority.isChecked
        )
        busy = true
        ui.options.isVisible = false
        ui.heading.text = "正在识别"
        ui.status.text = if (requested == Mode.AUTO) {
            "动态决策 (P3) · 正在探测网络并选择最优划分…"
        } else {
            "${requested.label} (${requested.code}) · 正在提取文字…"
        }

        lifecycleScope.launch {
            try {
                val result = router.recognize(requested, bitmap, options, rawJpegBytes)
                val route = when {
                    result.requestedMode == Mode.AUTO && result.fallbackUsed ->
                        "动态决策 → ${result.effectiveMode.label} (自动回退)"
                    result.requestedMode == Mode.AUTO ->
                        "动态决策 → ${result.effectiveMode.label} (${result.effectiveMode.code})"
                    else ->
                        "${result.effectiveMode.label} (${result.effectiveMode.code})"
                }
                ui.heading.text = "识别结果"
                ui.status.text = "$route · ${result.elapsedMs} ms"
                ui.metricsDetail.text = buildMetricsText(result)
                ui.photo.setImageBitmap(result.markedImage ?: bitmap)
                ui.photo.contentDescription = "识别结果图片"
                lastRecognizedText = result.text
                ui.recognizedText.text = result.text.ifBlank { "未检测到文字，可调整参数后重试。" }
                ui.output.isVisible = true
                ui.root.scrollTo(0, 0)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                showSettings()
                val detail = e.message?.take(120) ?: e.javaClass.simpleName
                ui.status.text = if (requested != Mode.LOCAL) {
                    "远程识别失败：$detail（请检查服务器地址/网络，或改用本地/动态模式）"
                } else {
                    "识别失败：$detail，请重试或更换图片。"
                }
            } finally {
                busy = false
                updateMode()
            }
        }
        ui.root.scrollTo(0, 0)
    }

    private fun buildMetricsText(result: RecognitionResult): String {
        val sb = StringBuilder()
        sb.append(result.metrics.formatDetails(result.effectiveMode))
        result.decision?.let {
            sb.append("\n决策依据：").append(it.formatSummary())
        }
        result.fallbackNote?.let {
            sb.append("\n回退说明：").append(it)
        }
        sb.append("\n日志已追加：ocr_experiment_log.csv")
        return sb.toString()
    }

    private fun copyResultText() {
        if (lastRecognizedText.isBlank()) {
            Toast.makeText(this, "当前没有可复制的文字", Toast.LENGTH_SHORT).show()
            return
        }
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("OCR识别结果", lastRecognizedText))
        Toast.makeText(this, "已复制到剪贴板", Toast.LENGTH_SHORT).show()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean("confirmed", confirmed)
        outState.putBoolean("expanded", expanded)
        outState.putBoolean("serverExpanded", serverExpanded)
    }
}
