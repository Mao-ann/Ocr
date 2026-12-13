package cn.scut.ocr

import android.content.ActivityNotFoundException
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import cn.scut.ocr.databinding.HomeBinding
import java.io.File
import java.io.IOException

class HomeActivity : AppCompatActivity() {
    private var capture: File? = null
    private val review = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        discardCapture()
    }
    private val gallery = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) openReview(uri)
    }
    private val camera = registerForActivityResult(ActivityResultContracts.TakePicture()) { saved ->
        val file = capture
        if (saved && file != null && file.length() > 0) openReview(photoUri(file))
        else discardCapture()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        capture = savedInstanceState?.getString("capture")?.let(::File)
        val binding = HomeBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.gallery.setOnClickListener {
            try {
                gallery.launch(arrayOf("image/*"))
            } catch (e: ActivityNotFoundException) {
                message("此设备没有可用的图片选择器")
            }
        }
        binding.camera.setOnClickListener {
            try {
                val dir = File(cacheDir, "camera").apply { mkdirs() }
                val file = File.createTempFile("capture-", ".jpg", dir)
                capture = file
                camera.launch(photoUri(file))
            } catch (e: IOException) {
                message("无法保存照片，请检查可用空间")
            } catch (e: ActivityNotFoundException) {
                discardCapture()
                message("此设备没有可用的相机")
            } catch (e: SecurityException) {
                discardCapture()
                message("系统限制了相机访问")
            }
        }
    }

    private fun photoUri(file: File) =
        FileProvider.getUriForFile(this, "$packageName.photos", file)

    private fun openReview(uri: Uri) {
        review.launch(Intent(this, ScanActivity::class.java).setData(uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
    }

    private fun discardCapture() {
        capture?.delete()
        capture = null
    }

    private fun message(text: String) = Toast.makeText(this, text, Toast.LENGTH_LONG).show()

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString("capture", capture?.path)
    }
}
