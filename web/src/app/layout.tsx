import type { Metadata, Viewport } from "next";
import { IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google";
import "./globals.css";

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#090b10",
};

const ibmPlexSans = IBM_Plex_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-ibm-sans",
  display: "swap",
});

const ibmPlexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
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
