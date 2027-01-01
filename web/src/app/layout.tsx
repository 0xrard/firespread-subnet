import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import "./globals.css";

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#090b10",
};

const ibmPlexSans = localFont({
  src: "../fonts/IBMPlexSans-Variable.ttf",
  variable: "--font-ibm-sans",
  display: "swap",
  weight: "400 700",
});

const ibmPlexMono = localFont({
  src: [
    { path: "../fonts/IBMPlexMono-Regular.ttf", weight: "400", style: "normal" },
    { path: "../fonts/IBMPlexMono-Medium.ttf", weight: "500", style: "normal" },
    { path: "../fonts/IBMPlexMono-SemiBold.ttf", weight: "600", style: "normal" },
  ],
  variable: "--font-ibm-mono",
  display: "swap",
});

export const metadata: Metadata = {
  metadataBase: new URL("https://firespread-subnet-agjc.vercel.app"),
  title: "FireSpread — Decentralized Wildfire Spread Forecasting on Bittensor",
  description:
    "Live 6–12h Australian wildfire spread probabilities produced by competing Bittensor AI miners and verified automatically against NASA FIRMS VIIRS satellite overpasses.",
  icons: {
    icon: "/logo.png",
    shortcut: "/logo.png",
    apple: "/logo.png",
  },
  openGraph: {
    title: "FireSpread — Bittensor Wildfire Spread Subnet (Testnet NetUID 781)",
    description:
      "Competing AI & physics models forecast 6–12h wildfire spread probabilities verified automatically against real NASA FIRMS VIIRS satellite overpasses.",
    images: ["/logo.png"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`dark ${ibmPlexSans.variable} ${ibmPlexMono.variable}`}>
      <body className="antialiased selection:bg-orange-500/30 selection:text-orange-100">
        {children}
      </body>
    </html>
  );
}
