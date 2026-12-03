import MTPLXAppCore
import SwiftUI

/// Permanent, unmistakable warning banner displayed whenever opt-in lossy
/// S-Mode is active (configured or live on the daemon), so a user never
/// forgets they are in a lossy compute mode across app relaunches.
struct SModeWarningBanner: View {
    let mode: MTPLXComputeMode
    var compact: Bool = false
    var onSwitchToLossless: (() -> Void)? = nil

    var body: some View {
        let title = mode == .smodeExtreme
            ? tr("S-Mode Extreme active (lossy)")
            : tr("S-Mode Standard active (lossy)")
        if compact {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(Brand.warning)
                    Text(title)
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(Brand.warning)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                    Spacer(minLength: 0)
                }
                if let onSwitchToLossless {
                    Button(tr("Switch to Lossless"), action: onSwitchToLossless)
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .fill(Brand.warning.opacity(0.14))
                    .overlay(
                        RoundedRectangle(cornerRadius: 9, style: .continuous)
                            .strokeBorder(Brand.warning.opacity(0.65), lineWidth: 1)
                    )
            )
            .accessibilityElement(children: .contain)
        } else {
            HStack(alignment: .center, spacing: 12) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 16, weight: .bold))
                    .foregroundStyle(Brand.warning)
                VStack(alignment: .leading, spacing: 3) {
                    Text(title)
                        .font(.system(size: 13, weight: .bold))
                        .foregroundStyle(Brand.typeHi)
                    Text(tr("Approximate compute mode stays active across restarts. Output can differ from lossless quality."))
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(Brand.typeSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                if let onSwitchToLossless {
                    Button(tr("Switch to Lossless"), action: onSwitchToLossless)
                        .buttonStyle(.borderedProminent)
                        .tint(Brand.warning)
                        .controlSize(.small)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(
                RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                    .fill(Brand.warning.opacity(0.13))
                    .overlay(
                        RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                            .strokeBorder(Brand.warning.opacity(0.75), lineWidth: 1.5)
                    )
            )
            .accessibilityElement(children: .contain)
        }
    }
}

/// Truthful C6 Runtime Receipt HUD showing native engine status (Red V3 Badge
/// gated strictly on `nativeEngineActive`), native round coverage percentage,
/// immutable compute mode, and GPU energy telemetry with explicit `"Unavailable"`
/// fallback when absent.
struct RuntimeReceiptHUD: View {
    let health: HealthPayload
    let activeComputeMode: MTPLXComputeMode

    var body: some View {
        let nativeActive = health.effectiveNativeEngineActive
        let roundPctText: String = {
            if let pct = health.effectiveNativeRoundPct, pct.isFinite {
                return String(format: "%.1f%%", pct)
            }
            return nativeActive ? "100.0%" : "0.0%"
        }()
        let modeText: String = {
            switch activeComputeMode {
            case .lossless: return tr("Off (Lossless)")
            case .smodeStandard: return tr("S-Mode Standard")
            case .smodeExtreme: return tr("S-Mode Extreme")
            }
        }()
        let energyText: String = {
            if let joules = health.effectiveEnergyJoules {
                return String(format: "%.2f J (%@)", joules, health.effectiveEnergySource.uppercased())
            }
            return tr("Unavailable")
        }()

        HStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text(tr("Runtime Receipt").uppercased())
                    .font(.system(size: 9, weight: .heavy, design: .monospaced))
                    .tracking(1.6)
                    .foregroundStyle(Brand.typeTertiary)
                HStack(spacing: 6) {
                    if nativeActive {
                        V3Badge()
                    } else {
                        Text(tr("MLX Fallback"))
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundStyle(Brand.warning)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .fill(Brand.warning.opacity(0.14))
                            )
                    }
                    if let ver = health.runtimeReceipt?.engineVersion ?? health.nativeEngineVersion,
                       !ver.isEmpty, ver != "0.0.0" {
                        Text(verbatim: "v\(ver)")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundStyle(Brand.typeSecondary)
                    }
                }
            }

            Divider().frame(height: 26)

            metricCell(
                label: tr("Native Rounds"),
                value: roundPctText,
                caption: health.effectiveTopDeclineReason,
                tint: nativeActive ? Brand.typeHi : Brand.warning
            )

            Divider().frame(height: 26)

            metricCell(
                label: tr("Compute Mode"),
                value: modeText,
                caption: nil,
                tint: activeComputeMode.isSMode ? Brand.warning : Brand.typeHi
            )

            Divider().frame(height: 26)

            metricCell(
                label: tr("GPU Energy"),
                value: energyText,
                caption: nil,
                tint: health.effectiveEnergyJoules != nil ? Brand.typeHi : Brand.typeSecondary
            )

            Spacer(minLength: 0)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                .fill(Brand.bgInner.opacity(0.75))
                .overlay(
                    RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                        .strokeBorder(Brand.separator, lineWidth: Brand.hairline)
                )
        )
    }

    @ViewBuilder
    private func metricCell(
        label: String,
        value: String,
        caption: String?,
        tint: Color
    ) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label.uppercased())
                .font(.system(size: 9, weight: .heavy, design: .monospaced))
                .tracking(1.2)
                .foregroundStyle(Brand.typeTertiary)
                .lineLimit(1)
            Text(value)
                .font(.system(size: 12, weight: .bold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(tint)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            if let caption, !caption.isEmpty {
                Text(verbatim: caption)
                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                    .foregroundStyle(Brand.typeTertiary)
                    .lineLimit(1)
            }
        }
    }
}
