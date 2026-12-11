import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Exoplanet Classifier — KOI vetting workbench",
  description:
    "Classify Kepler Objects of Interest as confirmed planets or false positives with an XGBoost baseline and a dual-branch 1D CNN over phase-folded light curves.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="font-sans">{children}</body>
    </html>
  );
}
