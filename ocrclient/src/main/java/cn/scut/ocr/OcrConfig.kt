package cn.scut.ocr

import android.content.Context
import java.net.URI

class OcrConfig(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    var serverUrl: String
        get() = prefs.getString(KEY_SERVER_URL, DEFAULT_SERVER_URL) ?: DEFAULT_SERVER_URL
        set(value) {
            prefs.edit().putString(KEY_SERVER_URL, normalizeBaseUrl(value)).apply()
        }

    var networkProfile: String
        get() = prefs.getString(KEY_NETWORK_PROFILE, "Direct") ?: "Direct"
        set(value) {
            prefs.edit().putString(KEY_NETWORK_PROFILE, value).apply()
        }

    fun applyPortPreset(profileName: String, port: Int): String {
        val updated = replaceOrSetPort(serverUrl, port)
        serverUrl = updated
        networkProfile = profileName
        return updated
    }

    companion object {
        private const val PREFS_NAME = "ocr_client_config"
        private const val KEY_SERVER_URL = "server_url"
        private const val KEY_NETWORK_PROFILE = "network_profile"
        const val DEFAULT_HOST = "8.138.218.201"
        const val DEFAULT_SERVER_URL = "http://$DEFAULT_HOST:8000"

        fun normalizeBaseUrl(rawUrl: String): String {
            val trimmed = rawUrl.trim().trimEnd('/')
            if (trimmed.isEmpty()) return DEFAULT_SERVER_URL
            return if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
                trimmed
            } else {
                "http://$trimmed"
            }
        }

        fun replaceOrSetPort(rawUrl: String, newPort: Int): String {
            val normalized = normalizeBaseUrl(rawUrl)
            return try {
                val uri = URI(normalized)
                val scheme = uri.scheme ?: "http"
                val host = uri.host ?: DEFAULT_HOST
                "$scheme://$host:$newPort"
            } catch (_: Exception) {
                "http://$DEFAULT_HOST:$newPort"
            }
        }
    }
}
