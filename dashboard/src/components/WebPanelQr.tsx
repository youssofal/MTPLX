import { useEffect, useState } from "react";
import QRCode from "qrcode";

// The panel's LAN address as a QR code, so a phone on the same network
// opens the panel without typing anything. Black on white: the pair
// scanners read in any theme.

export function WebPanelQr({ host, port }: { host: string; port: number }) {
  const [qr, setQr] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    QRCode.toDataURL(`http://${host}:${port}/`, {
      width: 264,
      margin: 1,
      errorCorrectionLevel: "M",
      color: { dark: "#000000ff", light: "#ffffffff" },
    })
      .then((dataUrl) => {
        if (!cancelled) setQr(dataUrl);
      })
      .catch(() => {
        if (!cancelled) setQr(null);
      });
    return () => {
      cancelled = true;
    };
  }, [host, port]);

  if (!qr) return null;
  return <img className="settings-qr" src={qr} alt="" width={132} height={132} />;
}