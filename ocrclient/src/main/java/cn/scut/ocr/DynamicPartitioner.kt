package cn.scut.ocr

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.SystemClock
import java.util.Locale

data class PartitionDecision(
    val chosenMode: Mode,
    val networkAvailable: Boolean,
    val serverHealthy: Boolean,
    val rttMs: Double,
    val bandwidthMbps: Double,
    val estLocalMs: Double,
    val estCloudMs: Double,
    val estHybridMs: Double,
    val reason: String
) {
    fun formatSummary(): String {
        if (!networkAvailable) return "网络不可用 → 回退本地 (P0)"
        if (!serverHealthy) return "服务器不可达 → 回退本地 (P0)"
        return String.format(
            Locale.US,
            "RTT %.0fms | 上行 %.1fMbps | 预估 P0=%.0f / P1=%.0f / P2=%.0fms → %s (%s)",
            rttMs, bandwidthMbps, estLocalMs, estCloudMs, estHybridMs, chosenMode.code, reason
        )
    }
}

/**
 * Part C (P3) Dynamic Computation Partitioning decision engine.
 * Implements the offline-calibrated latency estimation model from Proposal Report Section 11:
 *   Eq (1): T_local(S)
 *   Eq (2): T_remote(S, R, B) = T_encode(S) + R + S/B + T_server(S) + T_return
 *   Eq (3): T_hybrid(S, Sc, R, B) = T_pre+det(S) + T_crop+encode(Sc) + R + Sc/B + T_server-rec(Sc) + T_return
 */
class DynamicPartitioner(
    context: Context,
    private val remoteClient: RemoteOcrClient
) {
    private val appContext = context.applicationContext

    @Volatile
    private var lastProbeUrl: String = ""
    @Volatile
    private var lastProbeTimeMs: Long = 0L
    @Volatile
    private var lastProbeResult: NetworkProbeResult? = null
    @Volatile
    private var lastChosenMode: Mode? = null

    fun invalidateProbeCache() {
        lastProbeTimeMs = 0L
        lastProbeResult = null
        lastChosenMode = null
    }

    fun isNetworkAvailable(): Boolean {
        val cm = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            ?: return false
        val network = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(network) ?: return false
        return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
    }

    fun probe(serverUrl: String, forceRefresh: Boolean = false): NetworkProbeResult {
        if (!isNetworkAvailable()) {
            invalidateProbeCache()
            return NetworkProbeResult(false, 0.0, 0.0, "", "无可用网络连接")
        }
        val normalized = OcrConfig.normalizeBaseUrl(serverUrl)
        val now = SystemClock.elapsedRealtime()
        val cached = lastProbeResult
        if (!forceRefresh && cached != null && lastProbeUrl == normalized && (now - lastProbeTimeMs) < PROBE_TTL_MS) {
            return cached
        }
        val fresh = remoteClient.probeNetwork(normalized)
        if (fresh.ok) {
            lastProbeUrl = normalized
            lastProbeTimeMs = now
            lastProbeResult = fresh
        } else {
            invalidateProbeCache()
        }
        return fresh
    }

    fun decide(
        serverUrl: String,
        imageWidth: Int,
        imageHeight: Int,
        imageSizeBytes: Long,
        forceProbe: Boolean = false
    ): PartitionDecision {
        val megapixels = (imageWidth.toDouble() * imageHeight.toDouble()) / 1_000_000.0
        val sizeKb = (imageSizeBytes.coerceAtLeast(1024L)).toDouble() / 1024.0
        val estLocalMs = estimateLocalMs(megapixels)

        if (!isNetworkAvailable()) {
            lastChosenMode = Mode.LOCAL
            return PartitionDecision(
                chosenMode = Mode.LOCAL,
                networkAvailable = false,
                serverHealthy = false,
                rttMs = 0.0,
                bandwidthMbps = 0.0,
                estLocalMs = estLocalMs,
                estCloudMs = Double.POSITIVE_INFINITY,
                estHybridMs = Double.POSITIVE_INFINITY,
                reason = "当前离线，自动回退本地"
            )
        }

        val probe = probe(serverUrl, forceRefresh = forceProbe)
        if (!probe.ok || probe.uploadBandwidthMbps <= 0.0) {
            lastChosenMode = Mode.LOCAL
            return PartitionDecision(
                chosenMode = Mode.LOCAL,
                networkAvailable = true,
                serverHealthy = false,
                rttMs = probe.rttMs,
                bandwidthMbps = 0.0,
                estLocalMs = estLocalMs,
                estCloudMs = Double.POSITIVE_INFINITY,
                estHybridMs = Double.POSITIVE_INFINITY,
                reason = "健康检查失败(${probe.message})，回退本地"
            )
        }

        val rttMs = probe.rttMs
        val bwMbps = probe.uploadBandwidthMbps
        // Convert Mbps -> KB/ms: 1 Mbps = 125 KB/s = 0.125 KB/ms (using 1000-based Mb, 1024-based KB)
        val bwKbPerMs = (bwMbps * 1_000_000.0) / (8.0 * 1024.0 * 1000.0)

        // Eq (2): Cloud P1 latency estimate
        val estEncodeFullMs = 8.0 + 0.04 * sizeKb
        val estUploadFullMs = sizeKb / bwKbPerMs
        val estServerFullMs = estimateServerFullMs(megapixels)
        val estCloudMs = estEncodeFullMs + rttMs + estUploadFullMs + estServerFullMs + RETURN_OVERHEAD_MS

        // Eq (3): Hybrid P2 latency estimate
        val estCropSizeKb = estimateHybridCropKb(sizeKb, megapixels)
        val estMobileDetCropMs = estimateMobileDetCropMs(megapixels)
        val estCropEncodeMs = 6.0 + 0.05 * estCropSizeKb
        val estUploadCropsMs = estCropSizeKb / bwKbPerMs
        val estServerRecMs = estimateServerRecMs(estCropSizeKb)
        val estHybridMs = estMobileDetCropMs + estCropEncodeMs + rttMs + estUploadCropsMs + estServerRecMs + RETURN_OVERHEAD_MS

        val candidates = listOf(
            Mode.LOCAL to estLocalMs,
            Mode.CLOUD to estCloudMs,
            Mode.HYBRID to estHybridMs
        )
        val best = candidates.minByOrNull { it.second }!!
        var chosen = best.first
        var reason = "预计耗时最低"

        // Hysteresis stability margin (Proposal Report Section 11.3):
        // Avoid frequent switching unless candidate beats previous mode by >= HYSTERESIS_MS and >= 5%.
        val prev = lastChosenMode
        if (prev != null && prev != chosen) {
            val prevEst = candidates.first { it.first == prev }.second
            val gainMs = prevEst - best.second
            val gainRatio = if (prevEst > 0.0) gainMs / prevEst else 0.0
            if (gainMs < HYSTERESIS_MS || gainRatio < HYSTERESIS_RATIO) {
                chosen = prev
                reason = "防抖保持${prev.code}(优势<${HYSTERESIS_MS.toInt()}ms)"
            }
        }

        lastChosenMode = chosen
        return PartitionDecision(
            chosenMode = chosen,
            networkAvailable = true,
            serverHealthy = true,
            rttMs = rttMs,
            bandwidthMbps = bwMbps,
            estLocalMs = estLocalMs,
            estCloudMs = estCloudMs,
            estHybridMs = estHybridMs,
            reason = reason
        )
    }

    // Offline-calibrated parameters from Redmi K70 Pro (P0) and Alibaba Cloud 4 vCPU ECS (P1/P2, PP-OCRv5)
    private fun estimateLocalMs(megapixels: Double): Double = 710.0 + 432.0 * megapixels

    private fun estimateMobileDetCropMs(megapixels: Double): Double = 155.0 + 370.0 * megapixels

    private fun estimateServerFullMs(megapixels: Double): Double = 420.0 + 340.0 * megapixels

    private fun estimateServerRecMs(cropKb: Double): Double = 375.0 + 0.85 * cropKb

    private fun estimateHybridCropKb(origKb: Double, megapixels: Double): Double {
        val ratio = (0.35 + 0.35 / (1.0 + megapixels)).coerceIn(0.30, 0.75)
        return (origKb * ratio).coerceAtLeast(16.0)
    }

    companion object {
        private const val PROBE_TTL_MS = 15_000L
        private const val RETURN_OVERHEAD_MS = 12.0
        private const val HYSTERESIS_MS = 60.0
        private const val HYSTERESIS_RATIO = 0.04
    }
}
