package cn.scut.ocr

import android.content.Context
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MetricsLogger(context: Context) {
    private val logFile: File = File(
        context.applicationContext.getExternalFilesDir(null) ?: context.applicationContext.filesDir,
        "ocr_experiment_log.csv"
    )
    private val lock = Any()
    private val timeFmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS", Locale.US)

    init {
        ensureHeader()
    }

    fun getFilePath(): String = logFile.absolutePath

    private fun ensureHeader() {
        synchronized(lock) {
            if (!logFile.exists() || logFile.length() == 0L) {
                logFile.parentFile?.mkdirs()
                FileWriter(logFile, false).use { it.write(HEADER + "\n") }
            }
        }
    }

    fun log(
        result: RecognitionResult,
        serverUrl: String,
        networkProfile: String,
        imageWidth: Int,
        imageHeight: Int,
        inputSizeBytes: Long
    ) {
        val m = result.metrics
        val d = result.decision
        val row = listOf(
            timeFmt.format(Date()),
            result.requestedMode.code,
            result.effectiveMode.code,
            result.fallbackUsed.toString(),
            networkProfile,
            serverUrl,
            imageWidth.toString(),
            imageHeight.toString(),
            inputSizeBytes.toString(),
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
            if (d != null && d.estHybridMs.isFinite()) fmt(d.estHybridMs) else ""
        ).joinToString(",") { escapeCsv(it) }

        synchronized(lock) {
            ensureHeader()
            FileWriter(logFile, true).use { it.write(row + "\n") }
        }
    }

    private fun fmt(v: Double): String = String.format(Locale.US, "%.2f", v)

    private fun escapeCsv(s: String): String =
        if (s.contains(",") || s.contains("\"") || s.contains("\n")) {
            "\"${s.replace("\"", "\"\"")}\""
        } else s

    companion object {
        private const val HEADER =
            "timestamp,requested_mode,effective_mode,fallback_used,network_profile,server_url," +
                "image_width,image_height,input_bytes,box_count,end_to_end_ms,mobile_compute_ms," +
                "mobile_det_ms,mobile_rec_ms,mobile_encode_ms,network_ms,http_rtt_ms,server_total_ms," +
                "server_det_ms,server_rec_ms,upload_bytes,download_bytes,probe_rtt_ms,probe_bw_mbps," +
                "est_local_ms,est_cloud_ms,est_hybrid_ms"
    }
}
