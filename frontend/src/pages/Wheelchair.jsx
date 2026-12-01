import { Link, useLocation } from "react-router-dom";
import { ArrowLeft, Brain } from "lucide-react";
import WheelchairAssistance from "../components/wheelchair/WheelchairAssistance";
import "./Wheelchair.css";

function Wheelchair() {
  const location = useLocation();
  const passedPrediction = location.state?.prediction || null;

  return (
    <div className="wheelchair-page">
      <nav className="wheelchair-navbar">
        <div className="wheelchair-logo">
          <div className="wheelchair-logo-icon">
            <Brain size={23} />
          </div>
          <span>NEURO-VISION</span>
        </div>

        <Link to="/dashboard" className="wheelchair-back-link">
          <ArrowLeft size={17} />
          Dashboard
        </Link>
      </nav>

      <main className="wheelchair-main">
        <WheelchairAssistance initialPrediction={passedPrediction} />
      </main>

      <footer className="wheelchair-footer">
        NEURO-VISION · Wheelchair Assistance Simulation Module
      </footer>
    </div>
  );
}

export default Wheelchair;
