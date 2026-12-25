import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL("https://firespread-subnet-agjc.vercel.app"),
  title: "FireSpread — Decentralized Wildfire Spread Forecasting on Bittensor",
  description:
    "Live 6–12h Australian wildfire spread probabilities produced by competing Bittensor AI miners and verified automatically against NASA FIRMS VIIRS satellite overpasses.",
  icons: {
    icon: "/logo.jpg",
    apple: "/logo.jpg",
  },
  openGraph: {
    title: "FireSpread — Bittensor Wildfire Spread Subnet (Testnet NetUID 781)",
    description:
      "Competing AI & physics models forecast 6–12h wildfire spread probabilities verified automatically against real NASA FIRMS VIIRS satellite overpasses.",
    images: ["/logo.jpg"],
  },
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
