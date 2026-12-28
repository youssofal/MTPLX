import Foundation

#if canImport(Darwin)
import Darwin
#endif

/// Best-effort primary LAN IPv4 of this Mac, used to show the web panel's
/// network address (and later a QR code for it). Returns nil when no private
/// IPv4 is found, so callers fall back to the loopback address.
public enum MTPLXLocalAddress {
    /// The first private IPv4 (10/8, 172.16/12, 192.168/16) on an up, running,
    /// non-loopback interface. Order follows the kernel's interface list.
    public static func primaryIPv4() -> String? {
        var result: String?
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0 else { return nil }
        defer { freeifaddrs(ifaddr) }
        var current = ifaddr
        while let ptr = current {
            defer { current = ptr.pointee.ifa_next }
            let flags = Int32(ptr.pointee.ifa_flags)
            guard (flags & IFF_UP) == IFF_UP,
                  (flags & IFF_RUNNING) == IFF_RUNNING,
                  (flags & IFF_LOOPBACK) == 0,
                  let addr = ptr.pointee.ifa_addr,
                  addr.pointee.sa_family == UInt8(AF_INET) else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            let rc = getnameinfo(
                addr,
                socklen_t(addr.pointee.sa_len),
                &host,
                socklen_t(host.count),
                nil,
                0,
                NI_NUMERICHOST
            )
            guard rc == 0 else { continue }
            let ip = String(cString: host)
            if result == nil, isPrivateIPv4(ip) {
                result = ip
            }
        }
        return result
    }

    /// True for RFC1918 private ranges, so a public address is never shown as
    /// the LAN address by mistake.
    public static func isPrivateIPv4(_ ip: String) -> Bool {
        let parts = ip.split(separator: ".").compactMap { Int($0) }
        guard parts.count == 4, parts.allSatisfy({ $0 >= 0 && $0 <= 255 }) else { return false }
        switch parts[0] {
        case 10: return true
        case 172: return parts[1] >= 16 && parts[1] <= 31
        case 192: return parts[1] == 168
        default: return false
        }
    }
}