import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Expose the FastAPI base URL to the browser for status messages
  env: {
    NEXT_PUBLIC_API_URL: process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000",
  },
};

export default nextConfig;
