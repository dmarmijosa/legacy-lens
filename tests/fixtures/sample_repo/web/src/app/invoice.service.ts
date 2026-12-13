import { Injectable } from '@angular/core';

export interface Invoice {
  id: number;
  total: number;
}

@Injectable({ providedIn: 'root' })
export class InvoiceService {
  private invoices: Invoice[] = [];

  add(invoice: Invoice): void {
    this.invoices.push(invoice);
  }

  totalAmount(): number {
    return this.invoices.reduce((sum, i) => sum + i.total, 0);
  }
}

export function formatCurrency(value: number): string {
  return `${value.toFixed(2)} EUR`;
}
