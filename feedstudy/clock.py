"""How far this PC's clock is from true time (SNTP, RFC 4330).

Feed latency is measured as (arrival on this PC) - (broker's timestamp). That difference is
only as good as this PC's clock, so the recorder samples the offset regularly and the
analysis corrects for it instead of assuming the clock is right.
"""
import socket
import struct
import time

NTP_EPOCH_DELTA = 2208988800          # seconds from 1900-01-01 to 1970-01-01
SERVERS = ("time.google.com", "time.cloudflare.com", "pool.ntp.org")


def _to_ntp(t):
    sec = int(t)
    frac = int((t - sec) * 2 ** 32)
    return struct.pack("!II", sec + NTP_EPOCH_DELTA, frac)


def _from_ntp(data, at):
    sec, frac = struct.unpack("!II", data[at:at + 8])
    return sec - NTP_EPOCH_DELTA + frac / 2 ** 32


def offset(server, timeout=2.0):
    """-> (offset_s, round_trip_s). offset > 0 means this PC's clock is BEHIND true time,
    so true_time = local_time + offset."""
    packet = bytearray(48)
    packet[0] = 0x23                   # LI 0, version 4, mode 3 (client)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        t1 = time.time()
        packet[40:48] = _to_ntp(t1)
        sock.sendto(bytes(packet), (server, 123))
        data, _ = sock.recvfrom(48)
        t4 = time.time()
    if len(data) < 48:
        raise ValueError("short NTP reply")
    t2 = _from_ntp(data, 32)           # server receive
    t3 = _from_ntp(data, 40)           # server transmit
    return ((t2 - t1) + (t3 - t4)) / 2.0, (t4 - t1) - (t3 - t2)


def best_offset(servers=SERVERS, tries=3):
    """The sample with the smallest round trip across a few servers (least network noise).
    -> dict(server, offset_s, rtt_s) or None if no server answered."""
    best = None
    for server in servers:
        for _ in range(tries):
            try:
                off, rtt = offset(server)
            except (OSError, ValueError):
                continue
            if best is None or rtt < best["rtt_s"]:
                best = {"server": server, "offset_s": off, "rtt_s": rtt}
    return best
