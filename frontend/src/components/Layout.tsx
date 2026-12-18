import { NavLink, Outlet } from "react-router-dom";
import { useAsync } from "../hooks/useAsync";
import { getHealth } from "../services/api";
import { Badge } from "./ui";

const links = [
  ["/", "Dashboard"],
  ["/dataset", "Dataset"],
  ["/training", "Model Training"],
  ["/evaluation", "Model Evaluation"],
  ["/predict", "Individual Prediction"],
  ["/batch", "Batch Prediction"],
  ["/about", "About Project"],
] as const;

export default function Layout() {
  const health = useAsync(getHealth);
  return (
    <div className="min-h-screen lg:flex">
      <aside className="bg-navy-900 text-white lg:sticky lg:top-0 lg:h-screen lg:w-64 lg:shrink-0">
        <div className="px-5 py-5">
          <div className="text-xl font-bold tracking-tight">PHISH-X</div>
          <div className="mt-1 text-xs leading-snug text-blue-200">Ensemble Machine Learning Based Phishing Detection System</div>
        </div>
        <nav className="flex gap-1 overflow-x-auto px-3 pb-3 lg:flex-col lg:overflow-visible">
          {links.map(([to, label]) => (
            <NavLink key={to} to={to} end={to === "/"}
              className={({ isActive }) =>
                `whitespace-nowrap rounded-lg px-3 py-2 text-sm transition ${isActive ? "bg-blue-600 text-white" : "text-blue-100 hover:bg-navy-800"}`}>
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="hidden px-5 py-4 text-xs lg:absolute lg:bottom-0 lg:block">
          {health.loading ? <Badge>Checking backend…</Badge>
            : health.error ? <Badge tone="red">Backend offline</Badge>
            : <Badge tone="green">Backend online</Badge>}
        </div>
      </aside>
      <main className="min-w-0 flex-1 p-4 sm:p-8">
        <div className="mx-auto max-w-6xl"><Outlet /></div>
      </main>
    </div>
  );
}
