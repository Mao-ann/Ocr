package cn.scut.ocr

import android.graphics.Bitmap
import android.os.Bundle
import android.widget.SeekBar
import android.widget.TextView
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

class ScanActivity : AppCompatActivity() {
    private lateinit var ui: ScanPageBinding
    private val router get() = (application as ReaderApp).router
    private var image: Bitmap? = null
    private var confirmed = false
    private var busy = false
    private var expanded = false
    private val mode: Mode get() = when (ui.modes.checkedRadioButtonId) {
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
        setupParameters()
        ui.expand.setOnClickListener {
            expanded = !expanded
            showParameters()
        }
        ui.modes.setOnCheckedChangeListener { _, _ -> updateMode() }
        ui.confirm.setOnClickListener {
            confirmed = true
            showSettings()
        }
        ui.again.setOnClickListener { showSettings() }
        ui.back.setOnClickListener { finish() }
        ui.recognize.setOnClickListener { recognize() }
        loadImage()
    }

    private fun loadImage() = lifecycleScope.launch {
        ui.status.text = "正在读取图片…"
        try {
            val bitmap = withContext(Dispatchers.IO) {
                val manager = Glide.with(applicationContext)
                val target = manager.asBitmap().load(intent.data)
                    .format(DecodeFormat.PREFER_ARGB_8888).disallowHardwareConfig()
                    .downsample(DownsampleStrategy.AT_MOST).submit(2560, 2560)
                try {
                    target.get().copy(Bitmap.Config.ARGB_8888, false)
                        ?: throw IllegalStateException("无法解码图片")
                } finally {
                    manager.clear(target)
                }
            }
            image = bitmap
            ui.photo.setImageBitmap(bitmap)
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

    private fun dimensions() = image?.let { "识别图像  ${it.width} × ${it.height} px" } ?: ""

    private fun showSettings() {
        ui.heading.text = "识别设置"
        ui.confirm.isVisible = false
        ui.options.isVisible = true
        ui.output.isVisible = false
        ui.photo.setImageBitmap(image)
        ui.photo.contentDescription = "待识别图片"
        ui.status.text = dimensions()
        showParameters()
        updateMode()
    }

    private fun showParameters() {
        ui.parameters.isVisible = expanded
        ui.expand.text = if (expanded) "收起 OCR 参数" else "展开 OCR 参数"
    }

    private fun updateMode() {
        val available = router.backend(mode) != null
        ui.availability.text = when {
            !available -> "${mode.label}服务尚未接入，请选择其他模式。"
            mode == Mode.AUTO -> "当前可用方案为${router.resolve(mode).label}。"
            else -> "图片将在本机处理。"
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

    private fun slider(bar: SeekBar, label: TextView, name: String, min: Int, max: Int,
                       initial: Int, format: (Int) -> String) {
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
        val backend = router.backend(requested) ?: return
        if (busy) return
        val options = OcrOptions(
            (maxOf(bitmap.width, bitmap.height) * (10 + ui.resize.progress) / 100).coerceAtLeast(1),
            ui.padding.progress, (1 + ui.score.progress) / 100f, (1 + ui.threshold.progress) / 100f,
            (10 + ui.unclip.progress) / 10f, ui.angle.isChecked, ui.angle.isChecked && ui.majority.isChecked
        )
        busy = true
        ui.options.isVisible = false
        ui.heading.text = "正在识别"
        val effective = router.resolve(requested).label
        val route = if (requested == Mode.AUTO) "动态决策 → $effective" else effective
        ui.status.text = "$route · 正在提取文字…"
        lifecycleScope.launch {
            try {
                val result = backend.recognize(bitmap, options)
                ui.heading.text = "识别结果"
                ui.status.text = "$route · ${result.elapsedMs} ms"
                ui.photo.setImageBitmap(result.markedImage ?: bitmap)
                ui.photo.contentDescription = "识别结果图片"
                ui.recognizedText.text = result.text.ifBlank { "未检测到文字，可调整参数后重试。" }
                ui.output.isVisible = true
                ui.root.scrollTo(0, 0)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                showSettings()
                ui.status.text = "识别失败，请重试或更换图片。"
            } finally {
                busy = false
                updateMode()
            }
        }
        ui.root.scrollTo(0, 0)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean("confirmed", confirmed)
        outState.putBoolean("expanded", expanded)
    }
}
