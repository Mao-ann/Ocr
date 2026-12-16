package cn.scut.ocr

import android.os.SystemClock
import okhttp3.Call
import okhttp3.EventListener
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit

data class HealthStatus(
    val ok: Boolean,
    val rttMs: Double,
    val model: String,
    val message: String
)

data class NetworkProbeResult(
    val ok: Boolean,
    val rttMs: Double,
    val uploadBandwidthMbps: Double,
    val model: String,
    val message: String
)

data class RemoteBox(
    val points: List<Pair<Float, Float>>
)

data class RemoteOcrResponse(
    val requestId: String,
    val text: String,
    val boxCount: Int,
    val boxes: List<RemoteBox>,
    val httpRttMs: Double,
    val uploadMs: Double,
    val downloadMs: Double,
    val uploadBytes: Long,
    val downloadBytes: Long,
    val serverDecodeMs: Double,
    val serverPreMs: Double,
    val serverDetMs: Double,
    val serverCropMs: Double,
    val serverClsMs: Double,
    val serverRecMs: Double,
    val serverPostMs: Double,
    val serverTotalMs: Double,
    val serverRequestTotalMs: Double
)

private class TimingEventListener : EventListener() {
    var reqBodyStartNs: Long = 0L
    var reqBodyEndNs: Long = 0L
    var respBodyStartNs: Long = 0L
    var respBodyEndNs: Long = 0L

    override fun requestBodyStart(call: Call) {
        reqBodyStartNs = SystemClock.elapsedRealtimeNanos()
    }

    override fun requestBodyEnd(call: Call, byteCount: Long) {
        reqBodyEndNs = SystemClock.elapsedRealtimeNanos()
    }

    override fun responseBodyStart(call: Call) {
        respBodyStartNs = SystemClock.elapsedRealtimeNanos()
    }

    override fun responseBodyEnd(call: Call, byteCount: Long) {
        respBodyEndNs = SystemClock.elapsedRealtimeNanos()
    }

    fun uploadMs(): Double =
        if (reqBodyStartNs > 0L && reqBodyEndNs >= reqBodyStartNs) {
            (reqBodyEndNs - reqBodyStartNs) / 1_000_000.0
        } else 0.0

    fun downloadMs(): Double =
        if (respBodyStartNs > 0L && respBodyEndNs >= respBodyStartNs) {
            (respBodyEndNs - respBodyStartNs) / 1_000_000.0
        } else 0.0
}

class RemoteOcrClient {
    private val client: OkHttpClient = OkHttpClient.Builder()
        .connectionPool(okhttp3.ConnectionPool(2, 4, TimeUnit.SECONDS))
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(90, TimeUnit.SECONDS)
        .writeTimeout(90, TimeUnit.SECONDS)
        .retryOnConnectionFailure(true)
        .build()

    private val probeClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(3, TimeUnit.SECONDS)
        .readTimeout(6, TimeUnit.SECONDS)
        .writeTimeout(6, TimeUnit.SECONDS)
        .retryOnConnectionFailure(true)
        .build()

    fun checkHealth(rawServerUrl: String): HealthStatus {
        val url = "${OcrConfig.normalizeBaseUrl(rawServerUrl)}/health"
        val req = Request.Builder().url(url).header("Connection", "close").get().build()
        val t0 = SystemClock.elapsedRealtimeNanos()
        return try {
            probeClient.newCall(req).execute().use { resp ->
                val body = resp.body?.string().orEmpty()
                val rttMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
                if (!resp.isSuccessful) {
                    HealthStatus(false, rttMs, "", "HTTP ${resp.code}")
                } else {
                    val json = JSONObject(body)
                    val ready = json.optBoolean("ready", false)
                    val model = json.optString("model", "PP-OCRv5")
                    HealthStatus(ready, rttMs, model, if (ready) "服务正常" else "模型未就绪")
                }
            }
        } catch (e: Exception) {
            val rttMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
            HealthStatus(false, rttMs, "", e.message ?: e.javaClass.simpleName)
        }
    }

    fun probeNetwork(rawServerUrl: String, probeSizeKb: Int = 64): NetworkProbeResult {
        val baseUrl = OcrConfig.normalizeBaseUrl(rawServerUrl)
        // Warm TCP connection + health check
        val health = checkHealth(baseUrl)
        if (!health.ok) {
            return NetworkProbeResult(false, health.rttMs, 0.0, health.model, health.message)
        }
        // Second health ping over warm connection gives accurate RTT R
        val warmHealth = checkHealth(baseUrl)
        val rttMs = if (warmHealth.ok) warmHealth.rttMs else health.rttMs

        // Lightweight uplink bandwidth probe via /net/upload
        val payload = ByteArray(probeSizeKb * 1024) { 0x31 }
        val uploadReq = Request.Builder()
            .url("$baseUrl/net/upload")
            .header("Connection", "close")
            .post(payload.toRequestBody("application/octet-stream".toMediaType()))
            .build()
        return try {
            val t0 = SystemClock.elapsedRealtimeNanos()
            probeClient.newCall(uploadReq).execute().use { resp ->
                resp.body?.bytes()
                val totalSec = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000_000.0
                if (!resp.isSuccessful) {
                    return NetworkProbeResult(true, rttMs, 5.0, health.model, "上行探测返回 HTTP ${resp.code}")
                }
                // Subtract one RTT to isolate payload transmission time
                val transferSec = (totalSec - (rttMs / 1000.0)).coerceAtLeast(totalSec * 0.25).coerceAtLeast(0.002)
                val mbps = ((payload.size * 8.0) / (transferSec * 1_000_000.0)).coerceIn(0.2, 200.0)
                NetworkProbeResult(true, rttMs, mbps, health.model, "探测成功")
            }
        } catch (e: Exception) {
            NetworkProbeResult(false, rttMs, 0.0, health.model, e.message ?: e.javaClass.simpleName)
        }
    }

    fun recognizeFull(
        rawServerUrl: String,
        imageBytes: ByteArray,
        fileName: String,
        requestId: String,
        options: OcrOptions
    ): RemoteOcrResponse {
        val url = "${OcrConfig.normalizeBaseUrl(rawServerUrl)}/ocr/full"
        val imageBody = imageBytes.toRequestBody("image/jpeg".toMediaType())
        val multipartBody = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("image", fileName, imageBody)
            .addFormDataPart("request_id", requestId)
            .addFormDataPart("padding", options.padding.toString())
            .addFormDataPart("max_side_len", options.maxSideLen.toString())
            .addFormDataPart("box_score_thresh", options.boxScoreThresh.toString())
            .addFormDataPart("box_thresh", options.boxThresh.toString())
            .addFormDataPart("un_clip_ratio", options.unClipRatio.toString())
            .addFormDataPart("do_angle", options.doAngle.toString())
            .addFormDataPart("most_angle", options.mostAngle.toString())
            .build()

        val uploadBytes = safeContentLength(multipartBody, imageBytes.size.toLong())
        val req = Request.Builder().url(url).post(multipartBody).build()
        return executeOcrRequest(req, requestId, uploadBytes, parseBoxes = true)
    }

    fun recognizeCrops(
        rawServerUrl: String,
        cropByteList: List<ByteArray>,
        imageName: String,
        imageWidth: Int,
        imageHeight: Int,
        requestId: String,
        options: OcrOptions
    ): RemoteOcrResponse {
        val url = "${OcrConfig.normalizeBaseUrl(rawServerUrl)}/ocr/recognize"
        val builder = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("request_id", requestId)
            .addFormDataPart("image_name", imageName)
            .addFormDataPart("image_width", imageWidth.toString())
            .addFormDataPart("image_height", imageHeight.toString())
            .addFormDataPart("do_angle", options.doAngle.toString())
            .addFormDataPart("most_angle", options.mostAngle.toString())

        val rawCropsBytes = cropByteList.sumOf { it.size.toLong() }
        cropByteList.forEachIndexed { idx, bytes ->
            builder.addFormDataPart(
                "crops",
                "crop_$idx.jpg",
                bytes.toRequestBody("image/jpeg".toMediaType())
            )
        }
        val multipartBody = builder.build()
        val uploadBytes = safeContentLength(multipartBody, rawCropsBytes)
        val req = Request.Builder().url(url).post(multipartBody).build()
        return executeOcrRequest(req, requestId, uploadBytes, parseBoxes = false)
    }

    private fun safeContentLength(body: MultipartBody, fallback: Long): Long =
        try {
            val len = body.contentLength()
            if (len > 0L) len else fallback
        } catch (_: Exception) {
            fallback
        }

    private fun executeOcrRequest(
        request: Request,
        requestId: String,
        uploadBytes: Long,
        parseBoxes: Boolean
    ): RemoteOcrResponse {
        val listener = TimingEventListener()
        val timedClient = client.newBuilder().eventListener(listener).build()
        val tHttpStart = SystemClock.elapsedRealtimeNanos()
        timedClient.newCall(request).execute().use { resp ->
            val respBytes = resp.body?.bytes() ?: ByteArray(0)
            val httpRttMs = (SystemClock.elapsedRealtimeNanos() - tHttpStart) / 1_000_000.0
            val respStr = String(respBytes, Charsets.UTF_8)
            if (!resp.isSuccessful) {
                throw IOException("HTTP ${resp.code}: $respStr")
            }

            val json = JSONObject(respStr)
            val timings = json.getJSONObject("timings")
            val serverTotalMs = timings.optDouble("server_total_ms", 0.0)
            val serverReqTotalMs = timings.optDouble("server_request_total_ms", serverTotalMs)
            val boxes = if (parseBoxes) parseBlocks(json.optJSONArray("blocks")) else emptyList()

            return RemoteOcrResponse(
                requestId = json.optString("request_id", requestId),
                text = json.optString("text", ""),
                boxCount = json.optInt("box_count", boxes.size),
                boxes = boxes,
                httpRttMs = httpRttMs,
                uploadMs = listener.uploadMs(),
                downloadMs = listener.downloadMs(),
                uploadBytes = uploadBytes,
                downloadBytes = respBytes.size.toLong(),
                serverDecodeMs = timings.optDouble("server_decode_ms", 0.0),
                serverPreMs = timings.optDouble("server_pre_ms", 0.0),
                serverDetMs = timings.optDouble("server_det_ms", 0.0),
                serverCropMs = timings.optDouble("server_crop_ms", 0.0),
                serverClsMs = timings.optDouble("server_cls_ms", 0.0),
                serverRecMs = timings.optDouble("server_rec_ms", 0.0),
                serverPostMs = timings.optDouble("server_post_ms", 0.0),
                serverTotalMs = serverTotalMs,
                serverRequestTotalMs = serverReqTotalMs
            )
        }
    }

    private fun parseBlocks(blocksArr: JSONArray?): List<RemoteBox> {
        if (blocksArr == null) return emptyList()
        val result = ArrayList<RemoteBox>(blocksArr.length())
        for (i in 0 until blocksArr.length()) {
            val blk = blocksArr.optJSONObject(i) ?: continue
            val boxArr = blk.optJSONArray("box") ?: continue
            val pts = ArrayList<Pair<Float, Float>>(boxArr.length())
            for (j in 0 until boxArr.length()) {
                val pt = boxArr.optJSONArray(j) ?: continue
                if (pt.length() >= 2) {
                    pts.add(Pair(pt.optDouble(0).toFloat(), pt.optDouble(1).toFloat()))
                }
            }
            if (pts.size >= 4) result.add(RemoteBox(pts))
        }
        return result
    }
}
