import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "دستیار آموزش برنامه‌نویسی",
  description:
    "دستیار هوشمند آموزش برنامه‌نویسی — پاسخ به سوالات فنی به زبان فارسی",
  keywords: ["برنامه‌نویسی", "آموزش", "هوش مصنوعی", "فارسی"],
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f0fdf4" },
    { media: "(prefers-color-scheme: dark)", color: "#052e16" },
  ],
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    /* dir="rtl" on <html> makes all default flow RTL.
       lang="fa" is the BCP-47 tag for Persian (Farsi). */
    <html lang="fa" dir="rtl" className="h-full">
      <body className="h-full bg-zinc-100 text-zinc-900 antialiased dark:bg-black dark:text-zinc-100">
        {children}
      </body>
    </html>
  );
}
