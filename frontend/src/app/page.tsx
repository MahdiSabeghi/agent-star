import { ChatWindow } from "@/components/chat/ChatWindow";

export default function Home() {
  return (
    <div className="flex min-h-dvh justify-center bg-zinc-100 dark:bg-black">
      <div className="flex h-dvh w-full max-w-[1200px] flex-col border-x border-zinc-200 bg-zinc-50 shadow-sm dark:border-zinc-800 dark:bg-zinc-950">
        <ChatWindow />
      </div>
    </div>
  );
}
