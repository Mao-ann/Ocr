package cn.scut.ocr

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Bundle
import android.view.WindowManager
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Headless/ADB-triggered formal benchmark runner for Part B & Part C evaluation.
 * Keeps HomeActivity UI completely untouched while automating N=10 formal sweeps.
 *
 * Usage via ADB:
 *   adb shell am start -n cn.scut.ocr/.BenchmarkActivity --es suite p0 --ei warmup 2 --ei formal 10 --ez reset true
 *   suites: p0 | direct | n1 | n2 | n3 | wifi_all | 5g | offline
 */
class BenchmarkActivity : AppCompatActivity() {

    private val app get() = application as ReaderApp
    private lateinit var logView: TextView
    private lateinit var scrollView: ScrollView

    private val perfImages = listOf(
        Triple("I1", "perf_001_720x540.jpg", "perf/perf_001_720x540.jpg"),
        Triple("I2", "perf_002_1600x1200.jpg", "perf/perf_002_1600x1200.jpg"),
        Triple("I3", "perf_003_3000x2250.jpg", "perf/perf_003_3000x2250.jpg")
    )

    private val stdOptions = OcrOptions(
        maxSideLen = 0,
        padding = 50,
        boxScoreThresh = 0.5f,
        boxThresh = 0.3f,
        unClipRatio = 1.6f,
        doAngle = true,
        mostAngle = true,
        jpegQuality = 90
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        logView = TextView(this).apply {
            textSize = 13f
            setPadding(32, 48, 32, 48)
            text = "OCR 自动批量实验启动中...\n"
        }
        scrollView = ScrollView(this).apply { addView(logView) }
        setContentView(scrollView)

        val suite = intent.getStringExtra("suite") ?: "p0"
        val warmup = intent.getIntExtra("warmup", 2).coerceIn(0, 5)
        val formal = intent.getIntExtra("formal", 10).coerceIn(1, 30)
        val reset = intent.getBooleanExtra("reset", false)
        val host = intent.getStringExtra("host") ?: OcrConfig.DEFAULT_HOST
        val outName = intent.getStringExtra("out") ?: "ocr_cloud_benchmark.csv"

        lifecycleScope.launch {
            runSuite(suite, warmup, formal, reset, host, outName)
        }
    }

    private fun appendLog(line: String) {
        runOnUiThread {
            logView.append("$line\n")
            scrollView.post { scrollView.fullScroll(ScrollView.FOCUS_DOWN) }
        }
    }

    private fun writeStatus(file: File, status: String) {
        file.parentFile?.mkdirs()
        file.writeText(status)
    }

    private suspend fun runSuite(
        suite: String,
        warmup: Int,
        formal: Int,
        reset: Boolean,
        host: String,
        outName: String
    ) = withContext(Dispatchers.IO) {
        val baseDir = getExternalFilesDir(null) ?: filesDir
        val csvFile = File(baseDir, outName)
        val statusFile = File(baseDir, "benchmark_status.txt")
        val timeFmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS", Locale.US)
        val deviceModel = "${Build.MANUFACTURER}_${Build.MODEL}".replace(",", " ")

        if (reset || !csvFile.exists() || csvFile.length() == 0L) {
            csvFile.parentFile?.mkdirs()
            FileWriter(csvFile, false).use { it.write(CSV_HEADER + "\n") }
        }

        // Build task list: Triple(profileTag, port, modes)
        val tasks: List<Triple<String, Int, List<Mode>>> = when (suite.lowercase(Locale.US)) {
            "p0" -> listOf(Triple("Local", 8000, listOf(Mode.LOCAL)))
            "direct" -> listOf(Triple("WiFi_Direct", 8000, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO)))
            "n1" -> listOf(Triple("N1", 8001, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO)))
            "n2" -> listOf(Triple("N2", 8002, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO)))
            "n3" -> listOf(Triple("N3", 8003, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO)))
            "wifi_all" -> listOf(
                Triple("Local", 8000, listOf(Mode.LOCAL)),
                Triple("WiFi_Direct", 8000, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO)),
                Triple("N1", 8001, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO)),
                Triple("N2", 8002, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO)),
                Triple("N3", 8003, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO))
            )
            "5g" -> listOf(Triple("5G_Direct", 8000, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO)))
            "5g_all" -> listOf(
                Triple("5G_Direct", 8000, listOf(Mode.CLOUD, Mode.HYBRID, Mode.AUTO)),
                Triple("5G_N2", 8002, listOf(Mode.AUTO)),
                Triple("5G_N3", 8003, listOf(Mode.AUTO))
            )
            "offline" -> listOf(Triple("Unreachable", 8999, listOf(Mode.AUTO)))
            else -> listOf(Triple("Local", 8000, listOf(Mode.LOCAL)))
        }

        val totalSteps = tasks.sumOf { it.third.size } * perfImages.size * (warmup + formal)
        var completed = 0
        appendLog("Suite=$suite | Host=$host | Device=$deviceModel | Warmup=$warmup Formal=$formal | Total=$totalSteps")
        writeStatus(statusFile, "RUNNING suite=$suite 0/$totalSteps")

        try {
            // Load 3 test images once
            val loadedImages = perfImages.map { (id, name, assetPath) ->
                val rawBytes = assets.open(assetPath).use { it.readBytes() }
                val bmp = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size)
                    .copy(Bitmap.Config.ARGB_8888, false)
                LoadedImage(id, name, rawBytes, bmp)
            }

            for ((profile, port, modes) in tasks) {
                val url = "http://$host:$port"
                app.config.serverUrl = url
                app.config.networkProfile = profile
                app.partitioner.invalidateProbeCache()
                appendLog("=== Profile: $profile ($url) ===")

                for (mode in modes) {
                    for (img in loadedImages) {
                        if (mode == Mode.AUTO) {
                            app.partitioner.invalidateProbeCache()
                        }
                        val totalLoops = warmup + formal
                        var sumFormal = 0.0
                        for (idx in 1..totalLoops) {
                            val isWarmup = idx <= warmup
                            val dataType = if (isWarmup) "warmup" else "formal"
                            val repeatIdx = if (isWarmup) idx else (idx - warmup)
                            val forceProbe = (mode == Mode.AUTO && idx == 1)

                            val res = app.router.recognize(
                                requestedMode = mode,
                                image = img.bitmap,
                                options = stdOptions,
                                rawImageBytes = img.rawBytes,
                                forceProbe = forceProbe,
                                logToDefaultCsv = false
                            )
                            val m = res.metrics
                            val d = res.decision
                            val row = listOf(
                                timeFmt.format(Date()),
                                suite,
                                deviceModel,
                                dataType,
                                repeatIdx.toString(),
                                img.id,
                                img.name,
                                res.requestedMode.code,
                                res.effectiveMode.code,
                                res.fallbackUsed.toString(),
                                profile,
                                url,
                                img.bitmap.width.toString(),
                                img.bitmap.height.toString(),
                                img.rawBytes.size.toString(),
                                m.boxCount.toString(),
                                fmt(m.endToEndMs),
                                fmt(m.mobileComputeMs),
                                fmt(m.mobileDetMs),
                                fmt(m.mobileRecMs),
                                fmt(m.mobileEncodeMs),
                                fmt(m.networkMs),
                                fmt(m.httpRttMs),
                                fmt(m.serverTotalMs),
                                fmt(m.serverDetMs),
                                fmt(m.serverRecMs),
                                m.uploadBytes.toString(),
                                m.downloadBytes.toString(),
                                if (d != null) fmt(d.rttMs) else "",
                                if (d != null) fmt(d.bandwidthMbps) else "",
                                if (d != null && d.estLocalMs.isFinite()) fmt(d.estLocalMs) else "",
                                if (d != null && d.estCloudMs.isFinite()) fmt(d.estCloudMs) else "",
                                if (d != null && d.estHybridMs.isFinite()) fmt(d.estHybridMs) else "",
                                d?.reason ?: (res.fallbackNote ?: "")
                            ).joinToString(",") { escapeCsv(it) }

                            FileWriter(csvFile, true).use { it.write(row + "\n") }
                            completed++
                            if (!isWarmup) sumFormal += m.endToEndMs
                            writeStatus(statusFile, "RUNNING suite=$suite $completed/$totalSteps [$profile ${mode.code} ${img.id} #$idx]")
                        }
                        val avg = sumFormal / formal
                        appendLog(String.format(Locale.US, "  [%s] %s %s: formal avg=%.1f ms (%d/%d)", profile, mode.code, img.id, avg, completed, totalSteps))
                    }
                }
            }

            // Restore default server config
            app.config.serverUrl = OcrConfig.DEFAULT_SERVER_URL
            app.config.networkProfile = "Direct"
            app.partitioner.invalidateProbeCache()

            writeStatus(statusFile, "DONE suite=$suite $completed/$totalSteps csv=${csvFile.absolutePath}")
            appendLog("\n[DONE] 已完成 $completed/$totalSteps 条记录！CSV: ${csvFile.absolutePath}")
        } catch (e: Exception) {
            writeStatus(statusFile, "ERROR suite=$suite ${e.javaClass.simpleName}: ${e.message}")
            appendLog("\n[ERROR] ${e.javaClass.simpleName}: ${e.message}")
        }
    }

    private fun fmt(v: Double): String = String.format(Locale.US, "%.2f", v)

    private fun escapeCsv(s: String): String =
        if (s.contains(",") || s.contains("\"") || s.contains("\n")) {
            "\"${s.replace("\"", "\"\"")}\""
        } else s

    private data class LoadedImage(
        val id: String,
        val name: String,
        val rawBytes: ByteArray,
        val bitmap: Bitmap
    )

    companion object {
        private const val CSV_HEADER =
            "timestamp,suite,device_model,data_type,repeat_index,image_id,image_name," +
                "requested_mode,effective_mode,fallback_used,network_profile,server_url," +
                "image_width,image_height,input_bytes,box_count,end_to_end_ms,mobile_compute_ms," +
                "mobile_det_ms,mobile_rec_ms,mobile_encode_ms,network_ms,http_rtt_ms,server_total_ms," +
                "server_det_ms,server_rec_ms,upload_bytes,download_bytes,probe_rtt_ms,probe_bw_mbps," +
                "est_local_ms,est_cloud_ms,est_hybrid_ms,decision_reason"
    }
}
