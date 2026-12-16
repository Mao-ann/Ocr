package cn.scut.ocr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.os.SystemClock
import com.benjaminwan.ocrlibrary.OcrEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.util.Locale
import java.util.UUID
import kotlin.math.max

enum class Mode(val label: String, val code: String) {
    LOCAL("本地检测", "P0"),
    CLOUD("云端检测", "P1"),
    HYBRID("混合检测", "P2"),
    AUTO("动态决策", "P3")
}

data class OcrOptions(
    val maxSideLen: Int,
    val padding: Int,
    val boxScoreThresh: Float,
    val boxThresh: Float,
    val unClipRatio: Float,
    val doAngle: Boolean,
    val mostAngle: Boolean,
    val jpegQuality: Int = 90
)

data class StageMetrics(
    val endToEndMs: Double = 0.0,
    val mobileComputeMs: Double = 0.0,
    val mobileDetMs: Double = 0.0,
    val mobileRecMs: Double = 0.0,
    val mobileEncodeMs: Double = 0.0,
    val networkMs: Double = 0.0,
    val httpRttMs: Double = 0.0,
    val serverTotalMs: Double = 0.0,
    val serverDetMs: Double = 0.0,
    val serverRecMs: Double = 0.0,
    val uploadBytes: Long = 0L,
    val downloadBytes: Long = 0L,
    val boxCount: Int = 0
) {
    fun formatDetails(effectiveMode: Mode): String {
        val uploadKb = uploadBytes / 1024.0
        val downloadKb = downloadBytes / 1024.0
        return when (effectiveMode) {
            Mode.LOCAL -> String.format(
                Locale.US,
                "端到端 %.0f ms | 手机计算 %.0f ms（检测 %.0f / 识别 %.0f）| 文本框 %d | 传输 0 KB",
                endToEndMs, mobileComputeMs, mobileDetMs, mobileRecMs, boxCount
            )
            Mode.CLOUD -> String.format(
                Locale.US,
                "端到端 %.0f ms | 编码 %.0f ms | 网络 %.0f ms | 服务端 %.0f ms（检测 %.0f / 识别 %.0f）| 上传 %.1f KB / 下载 %.1f KB | 文本框 %d",
                endToEndMs, mobileEncodeMs, networkMs, serverTotalMs, serverDetMs, serverRecMs,
                uploadKb, downloadKb, boxCount
            )
            Mode.HYBRID -> String.format(
                Locale.US,
                "端到端 %.0f ms | 手机检测裁剪 %.0f ms + 编码 %.0f ms | 网络 %.0f ms | 服务端识别 %.0f ms | 上传 %.1f KB / 下载 %.1f KB | 文本框 %d",
                endToEndMs, mobileComputeMs, mobileEncodeMs, networkMs, serverTotalMs,
                uploadKb, downloadKb, boxCount
            )
            Mode.AUTO -> String.format(Locale.US, "端到端 %.0f ms", endToEndMs)
        }
    }
}

data class RecognitionResult(
    val text: String,
    val markedImage: Bitmap?,
    val elapsedMs: Long,
    val requestedMode: Mode = Mode.LOCAL,
    val effectiveMode: Mode = Mode.LOCAL,
    val fallbackUsed: Boolean = false,
    val fallbackNote: String? = null,
    val decision: PartitionDecision? = null,
    val metrics: StageMetrics = StageMetrics(endToEndMs = elapsedMs.toDouble())
)

fun interface RecognitionBackend {
    suspend fun recognize(image: Bitmap, options: OcrOptions, rawImageBytes: ByteArray?): RecognitionResult
}

class LocalOcrHolder(context: Context) {
    private val appContext = context.applicationContext
    val engine: OcrEngine by lazy { OcrEngine(appContext) }
    val mutex = Mutex()
}

class LocalBackend(private val holder: LocalOcrHolder) : RecognitionBackend {
    override suspend fun recognize(
        image: Bitmap,
        options: OcrOptions,
        rawImageBytes: ByteArray?
    ): RecognitionResult = withContext(Dispatchers.Default) {
        holder.mutex.withLock {
            val tStart = SystemClock.elapsedRealtimeNanos()
            val marked = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
            val result = holder.engine.detect(
                image, marked, options.padding, options.maxSideLen,
                options.boxScoreThresh, options.boxThresh, options.unClipRatio,
                options.doAngle, options.mostAngle
            )
            val endToEndMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
            val mobileDetMs = result.dbNetTime
            val mobileRecMs = result.textBlocks.sumOf { it.crnnTime }
            val metrics = StageMetrics(
                endToEndMs = endToEndMs,
                mobileComputeMs = result.detectTime,
                mobileDetMs = mobileDetMs,
                mobileRecMs = mobileRecMs,
                boxCount = result.textBlocks.size
            )
            RecognitionResult(
                text = result.strRes.trim(),
                markedImage = result.boxImg,
                elapsedMs = endToEndMs.toLong(),
                requestedMode = Mode.LOCAL,
                effectiveMode = Mode.LOCAL,
                metrics = metrics
            )
        }
    }
}

class CloudBackend(
    private val config: OcrConfig,
    private val client: RemoteOcrClient
) : RecognitionBackend {
    override suspend fun recognize(
        image: Bitmap,
        options: OcrOptions,
        rawImageBytes: ByteArray?
    ): RecognitionResult = withContext(Dispatchers.IO) {
        val tStart = SystemClock.elapsedRealtimeNanos()

        val tEncStart = SystemClock.elapsedRealtimeNanos()
        val uploadImgBytes = if (rawImageBytes != null && rawImageBytes.isNotEmpty()) {
            rawImageBytes
        } else {
            val baos = ByteArrayOutputStream()
            image.compress(Bitmap.CompressFormat.JPEG, options.jpegQuality.coerceIn(50, 100), baos)
            baos.toByteArray()
        }
        val encodeMs = (SystemClock.elapsedRealtimeNanos() - tEncStart) / 1_000_000.0

        val reqId = "p1-${UUID.randomUUID().toString().take(8)}"
        val resp = client.recognizeFull(
            rawServerUrl = config.serverUrl,
            imageBytes = uploadImgBytes,
            fileName = "upload.jpg",
            requestId = reqId,
            options = options
        )
        val endToEndMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
        val pureNetworkMs = max(0.0, resp.httpRttMs - resp.serverRequestTotalMs)
        val marked = drawBoxesOnCopy(image, resp.boxes)

        val metrics = StageMetrics(
            endToEndMs = endToEndMs,
            mobileEncodeMs = encodeMs,
            networkMs = pureNetworkMs,
            httpRttMs = resp.httpRttMs,
            serverTotalMs = resp.serverTotalMs,
            serverDetMs = resp.serverDetMs,
            serverRecMs = resp.serverRecMs,
            uploadBytes = resp.uploadBytes,
            downloadBytes = resp.downloadBytes,
            boxCount = resp.boxCount
        )
        RecognitionResult(
            text = resp.text.trim(),
            markedImage = marked,
            elapsedMs = endToEndMs.toLong(),
            requestedMode = Mode.CLOUD,
            effectiveMode = Mode.CLOUD,
            metrics = metrics
        )
    }

    private fun drawBoxesOnCopy(src: Bitmap, boxes: List<RemoteBox>): Bitmap {
        if (boxes.isEmpty()) return src
        val copy = src.copy(Bitmap.Config.ARGB_8888, true) ?: return src
        val canvas = Canvas(copy)
        val stroke = (max(src.width, src.height) / 360f).coerceAtLeast(3f)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#E53935")
            style = Paint.Style.STROKE
            strokeWidth = stroke
        }
        for (box in boxes) {
            if (box.points.size < 4) continue
            val path = Path()
            path.moveTo(box.points[0].first, box.points[0].second)
            for (i in 1 until box.points.size) {
                path.lineTo(box.points[i].first, box.points[i].second)
            }
            path.close()
            canvas.drawPath(path, paint)
        }
        return copy
    }
}

class HybridBackend(
    private val holder: LocalOcrHolder,
    private val config: OcrConfig,
    private val client: RemoteOcrClient
) : RecognitionBackend {
    override suspend fun recognize(
        image: Bitmap,
        options: OcrOptions,
        rawImageBytes: ByteArray?
    ): RecognitionResult = withContext(Dispatchers.IO) {
        val tStart = SystemClock.elapsedRealtimeNanos()

        // Step 1: Mobile preprocess + detection + perspective crop (M1 + M2 + M3)
        val (mobileNativeMs, mobileDetMs, cropByteList, encodeMs) = holder.mutex.withLock {
            val tMobileStart = SystemClock.elapsedRealtimeNanos()
            val detCrop = holder.engine.detectAndCrop(
                image,
                options.padding,
                options.maxSideLen,
                options.boxScoreThresh,
                options.boxThresh,
                options.unClipRatio
            )
            val nativeMs = (SystemClock.elapsedRealtimeNanos() - tMobileStart) / 1_000_000.0

            val tEncStart = SystemClock.elapsedRealtimeNanos()
            val q = options.jpegQuality.coerceIn(50, 100)
            val encoded = ArrayList<ByteArray>(detCrop.crops.size)
            for (cropBmp in detCrop.crops) {
                val baos = ByteArrayOutputStream()
                cropBmp.compress(Bitmap.CompressFormat.JPEG, q, baos)
                encoded.add(baos.toByteArray())
                cropBmp.recycle()
            }
            val encMs = (SystemClock.elapsedRealtimeNanos() - tEncStart) / 1_000_000.0
            Quadruple(nativeMs, detCrop.dbNetTime, encoded, encMs)
        }

        // Step 2: Upload cropped regions to server for M4 (Recognition) + M5 (Postprocess)
        val reqId = "p2-${UUID.randomUUID().toString().take(8)}"
        val resp = client.recognizeCrops(
            rawServerUrl = config.serverUrl,
            cropByteList = cropByteList,
            imageName = "hybrid_upload.jpg",
            imageWidth = image.width,
            imageHeight = image.height,
            requestId = reqId,
            options = options
        )
        val endToEndMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
        val pureNetworkMs = max(0.0, resp.httpRttMs - resp.serverRequestTotalMs)

        val metrics = StageMetrics(
            endToEndMs = endToEndMs,
            mobileComputeMs = mobileNativeMs,
            mobileDetMs = mobileDetMs,
            mobileEncodeMs = encodeMs,
            networkMs = pureNetworkMs,
            httpRttMs = resp.httpRttMs,
            serverTotalMs = resp.serverTotalMs,
            serverRecMs = resp.serverRecMs,
            uploadBytes = resp.uploadBytes,
            downloadBytes = resp.downloadBytes,
            boxCount = resp.boxCount
        )
        RecognitionResult(
            text = resp.text.trim(),
            markedImage = image,
            elapsedMs = endToEndMs.toLong(),
            requestedMode = Mode.HYBRID,
            effectiveMode = Mode.HYBRID,
            metrics = metrics
        )
    }

    private data class Quadruple<A, B, C, D>(val first: A, val second: B, val third: C, val fourth: D)
}

class RecognitionRouter(
    private val local: RecognitionBackend,
    private val cloud: RecognitionBackend?,
    private val hybrid: RecognitionBackend?,
    private val config: OcrConfig,
    private val partitioner: DynamicPartitioner,
    private val logger: MetricsLogger
) {
    private val backends = mapOf(Mode.LOCAL to local, Mode.CLOUD to cloud, Mode.HYBRID to hybrid)

    fun isAvailable(mode: Mode): Boolean =
        mode == Mode.AUTO || backends[mode] != null

    suspend fun recognize(
        requestedMode: Mode,
        image: Bitmap,
        options: OcrOptions,
        rawImageBytes: ByteArray?,
        forceProbe: Boolean = false,
        logToDefaultCsv: Boolean = true
    ): RecognitionResult {
        val estInputBytes = rawImageBytes?.size?.toLong()
            ?: ((image.width.toLong() * image.height.toLong()) / 4L).coerceAtLeast(32_768L)

        val result = if (requestedMode == Mode.AUTO) {
            val decision = withContext(Dispatchers.IO) {
                partitioner.decide(
                    serverUrl = config.serverUrl,
                    imageWidth = image.width,
                    imageHeight = image.height,
                    imageSizeBytes = estInputBytes,
                    forceProbe = forceProbe
                )
            }
            val chosenBackend = backends[decision.chosenMode] ?: local
            try {
                val res = chosenBackend.recognize(image, options, rawImageBytes)
                res.copy(
                    requestedMode = Mode.AUTO,
                    effectiveMode = decision.chosenMode,
                    decision = decision
                )
            } catch (e: Exception) {
                if (decision.chosenMode != Mode.LOCAL) {
                    // Runtime failure fallback to local execution (Proposal Report Section 11.3)
                    partitioner.invalidateProbeCache()
                    val fallbackRes = local.recognize(image, options, rawImageBytes)
                    fallbackRes.copy(
                        requestedMode = Mode.AUTO,
                        effectiveMode = Mode.LOCAL,
                        fallbackUsed = true,
                        fallbackNote = "${decision.chosenMode.label}失败(${e.message ?: "网络异常"})，已自动回退本地",
                        decision = decision
                    )
                } else {
                    throw e
                }
            }
        } else {
            val target = backends[requestedMode]
                ?: throw IllegalStateException("${requestedMode.label}服务尚未接入")
            target.recognize(image, options, rawImageBytes).copy(
                requestedMode = requestedMode,
                effectiveMode = requestedMode
            )
        }

        if (logToDefaultCsv) {
            withContext(Dispatchers.IO) {
                runCatching {
                    logger.log(
                        result = result,
                        serverUrl = config.serverUrl,
                        networkProfile = if (result.effectiveMode == Mode.LOCAL) "Local" else config.networkProfile,
                        imageWidth = image.width,
                        imageHeight = image.height,
                        inputSizeBytes = estInputBytes
                    )
                }
            }
        }
        return result
    }
}

class ReaderApp : android.app.Application() {
    val config by lazy { OcrConfig(this) }
    val remoteClient by lazy { RemoteOcrClient() }
    val partitioner by lazy { DynamicPartitioner(this, remoteClient) }
    val metricsLogger by lazy { MetricsLogger(this) }
    private val localHolder by lazy { LocalOcrHolder(this) }

    val router by lazy {
        RecognitionRouter(
            local = LocalBackend(localHolder),
            cloud = CloudBackend(config, remoteClient),
            hybrid = HybridBackend(localHolder, config, remoteClient),
            config = config,
            partitioner = partitioner,
            logger = metricsLogger
        )
    }
}
