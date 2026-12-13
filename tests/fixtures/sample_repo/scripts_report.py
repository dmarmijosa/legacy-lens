def monthly_report(invoices):
    """Sum invoices per month."""
    totals = {}
    for inv in invoices:
        totals[inv["month"]] = totals.get(inv["month"], 0) + inv["total"]
    return totals


class ReportWriter:
    def write(self, totals, path):
        with open(path, "w") as f:
            for month, total in sorted(totals.items()):
                f.write(f"{month},{total}\n")
