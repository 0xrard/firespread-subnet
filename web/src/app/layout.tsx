import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FireSpread — Decentralized Wildfire Spread Forecasting on Bittensor",
  description:
    "Live 6–12h Australian wildfire spread probabilities produced by competing Bittensor AI miners and verified automatically against NASA FIRMS VIIRS satellite overpasses.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased selection:bg-orange-500/30 selection:text-orange-100">
        {children}
      </body>
    </html>
  );
}
