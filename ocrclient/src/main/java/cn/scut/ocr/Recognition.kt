package cn.scut.ocr

import android.content.Context
import android.graphics.Bitmap
import com.benjaminwan.ocrlibrary.OcrEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

enum class Mode(val label: String) {
    LOCAL("本地检测"), CLOUD("云端检测"), HYBRID("混合检测"), AUTO("动态决策")
}

data class OcrOptions(
    val maxSideLen: Int,
    val padding: Int,
    val boxScoreThresh: Float,
    val boxThresh: Float,
    val unClipRatio: Float,
    val doAngle: Boolean,
    val mostAngle: Boolean
)

data class RecognitionResult(val text: String, val markedImage: Bitmap?, val elapsedMs: Long)

fun interface RecognitionBackend {
    suspend fun recognize(image: Bitmap, options: OcrOptions): RecognitionResult
}

class LocalBackend(context: Context) : RecognitionBackend {
    private val engine by lazy { OcrEngine(context.applicationContext) }
    private val mutex = Mutex()

    override suspend fun recognize(image: Bitmap, options: OcrOptions) = withContext(Dispatchers.Default) {
        mutex.withLock {
            val marked = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
            val result = engine.detect(image, marked, options.padding, options.maxSideLen,
                options.boxScoreThresh, options.boxThresh, options.unClipRatio,
                options.doAngle, options.mostAngle)
            RecognitionResult(result.strRes.trim(), result.boxImg, result.detectTime.toLong())
        }
    }
}

// Register server implementations here when deployment is ready.
class RecognitionRouter(
    local: RecognitionBackend,
    cloud: RecognitionBackend? = null,
    hybrid: RecognitionBackend? = null
) {
    private val backends = mapOf(Mode.LOCAL to local, Mode.CLOUD to cloud, Mode.HYBRID to hybrid)

    fun resolve(mode: Mode): Mode {
        if (mode != Mode.AUTO) return mode
        return listOf(Mode.HYBRID, Mode.CLOUD, Mode.LOCAL).first { backends[it] != null }
    }

    fun backend(mode: Mode): RecognitionBackend? = backends[resolve(mode)]
}

class ReaderApp : android.app.Application() {
    val router by lazy { RecognitionRouter(LocalBackend(this)) }
}
