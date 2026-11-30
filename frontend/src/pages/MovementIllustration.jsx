import { useId } from "react";
import "./MovementIllustration.css";

// ==========================================
// HAND ILLUSTRATION
// ==========================================

function Hand({ side = "left", gesture = "fist" }) {
  const id = useId().replace(/:/g, "");
  const isRight = side === "right";

  return (
    <svg
      className={`cartoon-hand ${side} hand-${side}`}
      viewBox="0 0 240 280"
      preserveAspectRatio="xMidYMid meet"
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      aria-label={`${side} ${gesture} hand`}
    >
      <defs>
        <linearGradient id={`${id}-skin`} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#FFD5AD" />
          <stop offset="55%" stopColor="#FFB77F" />
          <stop offset="100%" stopColor="#F49A68" />
        </linearGradient>

        <linearGradient id={`${id}-band`} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#A78BFA" />
          <stop offset="100%" stopColor="#7545E8" />
        </linearGradient>

        <filter id={`${id}-shadow`} x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="5" />
        </filter>
      </defs>

      <g
        className="hand-shape"
        transform={isRight ? "translate(240 0) scale(-1 1)" : undefined}
      >
        {/* Wrist shadow */}
        <ellipse
          cx="120"
          cy="265"
          rx="48"
          ry="9"
          fill="#8B5CF6"
          opacity="0.15"
          filter={`url(#${id}-shadow)`}
        />

        {/* Wrist */}
        <path
          d="
            M83 188
            C85 218 85 240 87 254
            C90 270 150 270 153 254
            C155 235 155 215 157 188 Z
          "
          fill={`url(#${id}-skin)`}
        />

        {gesture === "fist" ? (
          <>
            {/* Closed fist */}
            <path
              d="
                M75 181
                C64 166 61 143 63 120
                L66 84
                C67 68 80 62 91 69
                C99 53 117 54 124 68
                C136 53 155 60 158 77
                C173 69 188 81 186 99
                C187 124 178 159 168 178
                C158 197 145 204 120 204
                C98 204 84 196 75 181 Z
              "
              fill={`url(#${id}-skin)`}
              stroke="#F0A36F"
              strokeWidth="2"
            />

            {/* Fingers */}
            <g className="fist-fingers">
              <path
                d="M67 124 L68 80 C69 62 82 57 94 65 C101 71 100 82 99 95 L97 130 C96 149 69 151 67 124Z"
                fill={`url(#${id}-skin)`}
                stroke="#F0A36F"
                strokeWidth="2"
              />

              <path
                d="M96 120 L98 72 C99 55 114 50 126 61 C132 67 131 79 130 92 L127 128 C126 148 97 147 96 120Z"
                fill={`url(#${id}-skin)`}
                stroke="#F0A36F"
                strokeWidth="2"
              />

              <path
                d="M126 120 L129 77 C130 61 145 57 156 68 C162 74 161 86 160 99 L156 132 C154 150 125 148 126 120Z"
                fill={`url(#${id}-skin)`}
                stroke="#F0A36F"
                strokeWidth="2"
              />

              <path
                d="M155 126 L158 96 C160 80 174 77 183 88 C188 94 185 107 182 119 L175 146 C171 163 150 148 155 126Z"
                fill={`url(#${id}-skin)`}
                stroke="#F0A36F"
                strokeWidth="2"
              />
            </g>

            {/* Thumb */}
            <path
              d="M70 130 C52 117 42 130 43 145 C44 161 64 178 85 184 C101 190 114 178 108 163 C100 147 84 138 70 130 Z"
              fill={`url(#${id}-skin)`}
              stroke="#F0A36F"
              strokeWidth="2"
            />
          </>
        ) : (
          <>
            {/* Open palm */}
            <path
              d="
                M78 190
                C69 174 69 155 70 133
                L72 79
                C72 63 85 57 96 66
                C101 71 101 82 101 96
                L102 117
                L105 49
                C106 32 122 28 133 38
                C139 44 137 57 137 71
                L137 117
                L143 57
                C145 41 161 39 170 50
                C175 57 171 70 170 83
                L165 126
                L176 86
                C181 70 197 72 203 84
                C208 96 198 116 194 130
                C188 155 183 176 169 194
                C152 211 99 212 78 190 Z
              "
              fill={`url(#${id}-skin)`}
              stroke="#F0A36F"
              strokeWidth="2"
            />

            {/* Palm detail */}
            <path
              d="M94 160 C112 174 144 174 163 158"
              fill="none"
              stroke="#E99C70"
              strokeWidth="3"
              strokeLinecap="round"
              opacity="0.5"
            />

            {/* Thumb */}
            <path
              d="M77 143 C59 128 45 137 48 154 C51 170 66 182 83 185"
              fill={`url(#${id}-skin)`}
              stroke="#F0A36F"
              strokeWidth="2"
            />
          </>
        )}

        {/* Wristband */}
        <rect
          x="77"
          y="211"
          width="86"
          height="30"
          rx="12"
          fill={`url(#${id}-band)`}
          stroke="#7545E8"
          strokeWidth="2"
        />

        <path
          d="M88 218 H151"
          stroke="#FFFFFF"
          strokeWidth="2"
          opacity="0.25"
          strokeLinecap="round"
        />
      </g>
    </svg>
  );
}


// ==========================================
// BOTH FEET
// ==========================================

function Feet() {
  const id = useId().replace(/:/g, "");

  function SingleFoot({ className }) {
    return (
      <g className={className}>
        <path
          d="
            M48 255
            C42 232 43 211 47 188
            C50 165 40 139 39 111
            C37 88 43 69 55 64
            C65 58 76 67 79 81
            C82 59 97 52 109 62
            C120 49 136 56 140 72
            C154 65 168 77 165 94
            C178 105 171 128 164 150
            C158 175 155 204 158 229
            C160 243 155 255 145 261
            C119 275 76 275 55 263
            C51 261 49 258 48 255 Z
          "
          fill={`url(#${id}-footSkin)`}
          stroke="#EFA16F"
          strokeWidth="2.5"
        />

        <g fill={`url(#${id}-footSkin)`} stroke="#EFA16F" strokeWidth="2">
          <ellipse cx="53" cy="72" rx="15" ry="21" />
          <ellipse cx="81" cy="58" rx="14" ry="20" />
          <ellipse cx="109" cy="55" rx="13" ry="18" />
          <ellipse cx="137" cy="67" rx="12" ry="17" />
          <ellipse cx="161" cy="91" rx="10" ry="14" />
        </g>

        <g fill="#FFE5CF">
          <ellipse cx="53" cy="62" rx="6" ry="4" />
          <ellipse cx="81" cy="48" rx="5.5" ry="4" />
          <ellipse cx="109" cy="46" rx="5" ry="4" />
          <ellipse cx="137" cy="58" rx="4.5" ry="3.5" />
          <ellipse cx="161" cy="84" rx="4" ry="3" />
        </g>

        <path
          d="M67 165 C83 181 119 185 142 164"
          fill="none"
          stroke="#E99C70"
          strokeWidth="3"
          opacity="0.5"
        />
      </g>
    );
  }

  return (
    <svg
      className="cartoon-feet"
      viewBox="0 0 420 300"
      preserveAspectRatio="xMidYMid meet"
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      aria-label="Both feet illustration"
    >
      <defs>
        <linearGradient id={`${id}-footSkin`} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#FFD0A3" />
          <stop offset="55%" stopColor="#FFB77F" />
          <stop offset="100%" stopColor="#F49A68" />
        </linearGradient>
      </defs>

      <ellipse cx="105" cy="273" rx="65" ry="10" fill="#8B5CF6" opacity="0.15" />
      <ellipse cx="315" cy="273" rx="65" ry="10" fill="#8B5CF6" opacity="0.15" />

      <SingleFoot className="foot-left" />

      <g transform="translate(420 0) scale(-1 1)">
        <SingleFoot className="foot-right" />
      </g>
    </svg>
  );
}


// ==========================================
// TONGUE
// ==========================================

function Tongue() {
  const id = useId().replace(/:/g, "");

  return (
    <svg
      className="cartoon-tongue"
      viewBox="0 0 300 280"
      preserveAspectRatio="xMidYMid meet"
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      aria-label="Tongue movement illustration"
    >
      <defs>
        <linearGradient id={`${id}-mouth`} x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stopColor="#7C2949" />
          <stop offset="100%" stopColor="#42142B" />
        </linearGradient>

        <linearGradient id={`${id}-tongue`} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#FF8FA8" />
          <stop offset="100%" stopColor="#E94F83" />
        </linearGradient>
      </defs>

      <path
        d="M48 75 Q150 20 252 75 Q248 170 150 190 Q52 170 48 75Z"
        fill={`url(#${id}-mouth)`}
        stroke="#68223D"
        strokeWidth="5"
      />

      <path
        d="M61 79 Q150 48 239 79 L225 112 Q150 130 75 112Z"
        fill="#FFFFFF"
      />

      <path
        d="M82 154 Q150 178 218 154 L202 174 Q150 194 98 174Z"
        fill="#FFF0F2"
      />

      <g className="tongue-motion">
        <path
          d="M111 130 Q150 113 189 130 L194 211 Q190 253 150 260 Q110 253 106 211 Z"
          fill={`url(#${id}-tongue)`}
          stroke="#D83E73"
          strokeWidth="3"
        />

        <path
          d="M150 144 L150 235"
          stroke="#D83E73"
          strokeWidth="3"
          opacity="0.6"
          strokeLinecap="round"
        />
      </g>
    </svg>
  );
}


// ==========================================
// MAIN COMPONENT
// ==========================================

function MovementIllustration({ name }) {
  switch (name) {
    case "Left Fist":
      return (
        <div className="single-hand-container">
          <Hand side="left" gesture="fist" />
        </div>
      );

    case "Right Fist":
      return (
        <div className="single-hand-container">
          <Hand side="right" gesture="fist" />
        </div>
      );

    case "Both Fists":
      return (
        <div className="both-hands">
          <div className="both-hand-item">
            <Hand side="left" gesture="fist" />
          </div>

          <div className="both-hand-item">
            <Hand side="right" gesture="fist" />
          </div>
        </div>
      );

    case "Both Feet":
      return (
        <div className="single-movement-container">
          <Feet />
        </div>
      );

    case "Left Hand":
      return (
        <div className="single-hand-container">
          <Hand side="left" gesture="open" />
        </div>
      );

    case "Right Hand":
      return (
        <div className="single-hand-container">
          <Hand side="right" gesture="open" />
        </div>
      );

    case "Tongue":
      return (
        <div className="single-movement-container">
          <Tongue />
        </div>
      );

    default:
      return (
        <div className="movement-placeholder">
          No movement illustration available
        </div>
      );
  }
}

export default MovementIllustration;