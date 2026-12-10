"""Preserve the official CNINFO query response and distribution notice."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent / "SH600938-source"
INDEX = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
NOTICE = "https://static.cninfo.com.cn/finalpage/2025-10-10/1224703309.PDF"
FORM = {
    "pageNum": "1", "pageSize": "30", "column": "sse", "tabName": "fulltext",
    "searchkey": "中国海油", "seDate": "2025-10-09~2025-10-11",
}


def capture(url, name, form=None):
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/"}
    if form:
        headers["Content-Type"] = "application/x-www-form-urlencoded; charset=UTF-8"
    request = Request(url, data=urlencode(form).encode() if form else None, headers=headers)
    started = datetime.now(timezone.utc)
    with urlopen(request, timeout=25) as response:
        payload = response.read()
        status, final_url = response.status, response.geturl()
    ended = datetime.now(timezone.utc)
    if status != 200 or final_url != url:
        raise ValueError(f"Unexpected HTTP provenance for {url}")
    if form:
        found = [row for row in json.loads(payload).get("announcements", []) or []
                 if row["secCode"] == "600938" and row["announcementId"] == "1224703309"]
        if len(found) != 1 or not NOTICE.endswith(found[0]["adjunctUrl"]):
            raise ValueError("CNINFO did not return the expected issuer notice")
    elif not payload.startswith(b"%PDF-"):
        raise ValueError("Official notice did not return a PDF")
    with (ROOT / name).open("xb") as stream:
        stream.write(payload)
    receipt = {
        "request_url": url,
        "query_started_at": started.isoformat(),
        "system_observed_at": ended.isoformat(),
        "path": name,
        "transport": "Python urllib HTTPS with certificate verification",
        "exit_code": 0,
        "tls_verification_disabled": False,
        "transport_receipt": [str(status), "0", final_url, str(len(payload))],
        "historical_system_availability_proved": False,
        "personal_economic_admission": False,
        "sha256": sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
    if form:
        receipt.update(request_method="POST", request_form=form)
    with (ROOT / f"{name}.capture.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    capture(INDEX, "SH600938-query-v1.json", FORM)
    capture(NOTICE, "SH600938-1224703309-notice-v1.pdf")
